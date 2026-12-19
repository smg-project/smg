//! On a leader, the registry applies a probe verdict before [`Objects::tell_status`]
//! reports the object's current status. Connect and drain move the object only after
//! the store accepts or confirms the target status. A status change preserves the
//! published veto even if the object has seen one clear reading. Standbys and gateway
//! watchers apply the leader's logged status ([`mod@super::standby`]).
//!
//! Keep the status read and its report under one object mutation lock so the later
//! read wins. Take the store's membership lock inside it, never the reverse. The holder
//! takes its turn first for row writes ([`Objects`]). Decisions take no object mutation
//! lock. A first copy's cut takes the holder's turn and then the store lock, skipping
//! the object lock.
//!
//! Check the writer's `leads` under the object lock and again under the store lock.
//! The journal checks any named term when assigning the event its place. A missing row,
//! changed row revision or failed check prevents the status write. Leave reconciliation
//! to the next row write or object move after any rollback. Do not retry here.
//!
//! [`Objects::status_under`] cannot roll back a probe on a missing or replaced object.
//! A replacement can inherit a move before the driver reports it, so the writer must
//! reconcile the status. An in-place row write calls [`Objects::tell_row`]. A replicated
//! put or cut applies the table's status.

use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, WorkerId as ObjectId},
    worker::WorkerStatus as ObjectStatus,
};

use super::{
    super::object::{row_status, status},
    host_count, Laid, Objects, RowRevision, Since,
};
#[cfg(feature = "controller")]
use crate::worker_host::Lead;
use crate::{
    engine::view::WorkerId,
    store::{HealthWrite, LeadWord, MemoryStore},
};

/// An object's move: the status it left, then the one that stands.
type Moved = Option<(ObjectStatus, ObjectStatus)>;

/// How a status write dates its row's [`Since`]: [`Since::follow`] after a
/// write of one status, [`Since::anew`] after a cut laid whole.
type Dating = fn(&Since, ObjectStatus, Instant);

/// A status log entry shares model IDs in card order and carries no row. For status writes,
/// read them under the object lock before taking the store lock, only for a journal.
/// The standby applier holds the holder's turn instead of the object lock.
pub(super) fn served(object: &dyn Worker) -> Arc<[String]> {
    let mut ids = Vec::new();
    object.any_model(&mut |card| {
        ids.push(card.id.clone());
        false
    });
    ids.into()
}

#[derive(Clone, Copy)]
enum Write {
    Tell((ObjectStatus, ObjectStatus)),
    /// A row or policy rebuild of the same worker. The flag marks changed overload thresholds.
    Rebuilt(#[cfg(feature = "controller")] bool),
    Connect,
    Drain,
}

impl Write {
    fn next(self, from: ObjectStatus) -> Option<ObjectStatus> {
        let to = match self {
            Self::Tell(_) | Self::Rebuilt(..) => return None,
            Self::Connect if from == ObjectStatus::Draining => return None,
            Self::Connect => ObjectStatus::Ready,
            Self::Drain => ObjectStatus::Draining,
        };
        (to != from).then_some(to)
    }
}

impl<G: Generation> Objects<G> {
    #[cfg(feature = "controller")]
    /// Without a reading, the published verdict stands only where the
    /// leader still judges the worker.
    fn write_overload(
        &self,
        store: &MemoryStore,
        at: RowRevision,
        object: &Arc<dyn Worker>,
        word: LeadWord<'_>,
        reading: Option<bool>,
    ) -> bool {
        match (self.judges_overload(object.as_ref()), reading) {
            (false, Some(_)) | (true, None) => false,
            (true, Some(_)) | (false, None) => {
                self.publish_overload(store, at, object, word, reading)
            }
        }
    }

    /// `None` requests withdrawal of the veto. Update the object only if the store agrees.
    #[cfg(feature = "controller")]
    fn publish_overload(
        &self,
        store: &MemoryStore,
        at: RowRevision,
        object: &Arc<dyn Worker>,
        word: LeadWord<'_>,
        reading: Option<bool>,
    ) -> bool {
        let models = || served(object.as_ref());
        store.overload_told(at.row, at.revision, reading, word, models)
            && self
                .registry
                .set_worker_overloaded(object, reading.unwrap_or(false))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn judge_overload(
        &self,
        store: &MemoryStore,
        word: LeadWord<'_>,
        worker: &Arc<dyn Worker>,
        reading: Option<bool>,
    ) -> bool {
        let Some(id) = self.registry.get_id_by_url(worker.url()) else {
            return false;
        };
        let judge = |object: &Arc<dyn Worker>| {
            if !Arc::ptr_eq(object, worker) || !(word.leads)() {
                return (false, None);
            }
            let Some(at) = self.standing_of(&id, object) else {
                return (false, None);
            };
            (self.write_overload(store, at, object, word, reading), None)
        };
        self.registry
            .apply_if_revision(&id, worker.revision(), judge)
            .is_some_and(|(changed, _)| changed)
    }

    #[cfg(feature = "controller")]
    /// A snapshot may already have landed while the old monitor was stopping.
    pub(crate) fn reset_overload(&self, store: &MemoryStore, leader: Option<&dyn Lead>) {
        let _turn = self.turn.lock();
        let Some(leader) = leader else {
            self.registry.clear_all_overload_flags();
            return;
        };
        let term = leader.term();
        let word = LeadWord {
            term,
            leads: &|| term.is_some() && leader.term() == term,
        };
        for (id, veto) in store.told().overloads() {
            let Some(object) = self.object_of(id) else {
                continue;
            };
            if veto {
                self.judge_overload(store, word, &object, None);
            } else {
                self.drop_unpublished_veto(store, &object);
            }
        }
    }

    /// Check the row and object under the object lock, as reports do. A leader raises
    /// the row's veto first, so an object-only veto belongs to an ended term. A returning
    /// leader may have missed its stop while another leader cleared the row.
    #[cfg(feature = "controller")]
    fn drop_unpublished_veto(&self, store: &MemoryStore, object: &Arc<dyn Worker>) {
        let Some(id) = self.registry.get_id_by_url(object.url()) else {
            return;
        };
        let drop = |current: &Arc<dyn Worker>| {
            if Arc::ptr_eq(current, object) && current.is_overloaded() {
                let published = self
                    .standing_of(&id, current)
                    .and_then(|at| store.told_health(at.row, at.revision))
                    .is_some_and(|(_, veto)| veto);
                if !published {
                    self.registry.set_worker_overloaded(current, false);
                }
            }
            ((), None)
        };
        self.registry
            .apply_if_revision(&id, object.revision(), drop);
    }

    /// After a probe, pass the object's revision and the driver's `(old, new)` statuses.
    /// Report the status still current at that revision, which may have moved again.
    /// The driver's `leads` check names no journal term. See [`Self::status_under`] for rollback.
    pub(crate) fn tell_status(
        &self,
        store: &MemoryStore,
        id: &ObjectId,
        revision: u64,
        moved: (ObjectStatus, ObjectStatus),
        leads: &dyn Fn() -> bool,
    ) -> HealthWrite {
        let write = Write::Tell(moved);
        let word = LeadWord::of(leads);
        self.status_under(store, id, revision, None, word, write).0
    }

    /// Like [`Self::connect_row`] by object ID and object revision, with the driver's
    /// leadership check. Returns the object's transition, if any.
    pub(crate) fn connect(
        &self,
        store: &MemoryStore,
        id: &ObjectId,
        revision: u64,
        leads: &dyn Fn() -> bool,
    ) -> Moved {
        let word = LeadWord::of(leads);
        self.status_under(store, id, revision, None, word, Write::Connect)
            .1
    }

    /// Tell the store at the given row revision before marking the object ready and
    /// resetting its probe counters. Ready and draining objects keep their status and
    /// counters. A missing row or revision mismatch moves nothing. The caller checks
    /// its own term. This call supplies neither a leadership check nor a journal term.
    pub fn connect_row(&self, store: &MemoryStore, row: WorkerId, revision: u64) {
        self.connect_row_under(store, row, revision, LeadWord::FREE);
    }

    /// For a term that can end while waiting, guard [`Self::connect_row`] with [`LeadWord`].
    /// If either leadership check or the journal's term check fails, this call writes no
    /// status and leaves the object unchanged.
    pub(crate) fn connect_row_under(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        word: LeadWord<'_>,
    ) {
        self.row_status(store, row, revision, word, Write::Connect);
    }

    /// Tell the store before draining the object, with the same revision and caller
    /// checks as [`Self::connect_row`]. Return whether the object moved. A draining
    /// object stays put.
    pub fn drain_row(&self, store: &MemoryStore, row: WorkerId, revision: u64) -> bool {
        self.drain_row_under(store, row, revision, LeadWord::FREE)
    }

    /// Drain with the checks of [`Self::connect_row_under`]. The caller must check its
    /// term to distinguish lost leadership from a stale row.
    pub(crate) fn drain_row_under(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        word: LeadWord<'_>,
    ) -> bool {
        self.row_status(store, row, revision, word, Write::Drain)
            .is_some()
    }

    /// An in-place replacement inherits status while the table keeps its own. Report
    /// the object's current status under the row event's term if supplied. Set
    /// `rethresholded` if the object's overload thresholds changed.
    pub(super) fn tell_row(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        term: Option<u64>,
        #[cfg(feature = "controller")] rethresholded: bool,
    ) {
        let word = LeadWord {
            term,
            ..LeadWord::FREE
        };
        let write = Write::Rebuilt(
            #[cfg(feature = "controller")]
            rethresholded,
        );
        self.row_status(store, row, revision, word, write);
    }

    /// A replacement after a threshold change outside a row write can inherit an
    /// unreported probe move. Report its status while `leads` holds, without naming a
    /// term. Otherwise leave the table unchanged and take the row's status if it matches
    /// the revision used to build the object.
    pub(super) fn settle_row(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        leads: &dyn Fn() -> bool,
    ) {
        let word = LeadWord::of(leads);
        let write = Write::Rebuilt(
            #[cfg(feature = "controller")]
            true,
        );
        self.row_status(store, row, revision, word, write);
    }

    fn row_status(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        word: LeadWord<'_>,
        write: Write,
    ) -> Moved {
        let id = self.object(row)?;
        let object = self.registry.get(&id)?;
        self.status_under(store, &id, object.revision(), Some(revision), word, write)
            .1
    }

    /// `revision` guards the object. `seen` guards the row if the caller read it.
    /// If a probe or rebuild report fails, restore the matching row's status under the
    /// same lock, even on loss of leadership. A newer status may have landed there.
    /// Without that row revision no replicated status can land on the object, so undo
    /// a driver's move only if the object still holds its target status.
    fn status_under(
        &self,
        store: &MemoryStore,
        id: &ObjectId,
        revision: u64,
        seen: Option<u64>,
        word: LeadWord<'_>,
        write: Write,
    ) -> (HealthWrite, Moved) {
        let under = |object: &Arc<dyn Worker>| {
            let from = object.status();
            let left = match write {
                Write::Tell((left, took)) if took == from => Some(left),
                _ => None,
            };
            let standing = self.standing_of(id, object);
            let read = |revision: u64| seen.is_none_or(|seen| seen == revision);
            let Some(standing) = standing.filter(|standing| read(standing.revision)) else {
                return (HealthWrite::Stale, left);
            };
            let next = write.next(from);
            let status = row_status(next.unwrap_or(from));
            let told = if (word.leads)() {
                let models = || served(object.as_ref());
                #[cfg(feature = "controller")]
                if let (Write::Rebuilt(changed), Some(_)) = (write, self.overload_defaults) {
                    // Discard the old thresholds' veto. A rebuild starts clear when thresholds
                    // change, so a veto already on the object came from an intervening report.
                    // Keep that veto while the leader still judges this worker.
                    if changed && !object.is_overloaded() {
                        self.publish_overload(store, standing, object, word, None);
                    } else {
                        self.write_overload(store, standing, object, word, None);
                    }
                }
                let models = store.journals().then(models);
                store.status_told(standing.row, status, standing.revision, word, models)
            } else {
                HealthWrite::Stale
            };
            if told.stands().is_none() {
                let back = match write {
                    Write::Tell(_) | Write::Rebuilt(..) => {
                        Self::table_status(store, standing).or(left)
                    }
                    Write::Connect | Write::Drain => None,
                };
                return (told, back);
            }
            if next.is_some() && matches!(write, Write::Connect) {
                if let Some(state) = object.runtime_state() {
                    state.consecutive_failures_reset();
                    state.consecutive_successes_reset();
                    state.total_pending_probes_reset();
                }
            }
            (told, next)
        };
        let written = self.registry.apply_if_revision(id, revision, under);
        // Date the resulting status, including a rollback, in a second turn of the object lock.
        if written.is_some() {
            self.date_status(id, revision, Since::follow);
        }
        written.unwrap_or((HealthWrite::Stale, None))
    }

    /// The status the table holds for the row an object was built from,
    /// where the row is still at that revision
    /// ([`MemoryStore::told_status`]); no row is copied. Read under the
    /// object's mutation lock, so of two such reads the later one's status
    /// stays on the object.
    fn table_status(store: &MemoryStore, standing: RowRevision) -> Option<ObjectStatus> {
        store
            .told_status(standing.row, standing.revision)
            .map(status)
    }

    /// Copy the row's told status onto its object under the lock the
    /// health adapter writes under, where the object's entry still names
    /// that row at its current revision. The registry writes the status and
    /// tells it. Dated as a move ([`Since::follow`]).
    pub(super) fn copy_status(&self, store: &MemoryStore, row: WorkerId) {
        self.copy_status_dated(store, row, Since::follow);
    }

    /// [`Self::copy_status`], with how the status is dated after the
    /// write: [`Since::follow`] for one told status, [`Since::anew`] for a
    /// row of a cut laid whole.
    #[inline(never)]
    pub(super) fn copy_status_dated(&self, store: &MemoryStore, row: WorkerId, dating: Dating) {
        let Some(id) = self.object(row) else {
            return;
        };
        let Some(object) = self.registry.get(&id) else {
            self.copy_status_alone(store, row, &id);
            return;
        };
        let write = |object: &Arc<dyn Worker>| {
            let next = self
                .standing_of(&id, object)
                .and_then(|standing| Self::table_status(store, standing));
            // The registry writes it, as it writes the adapter's: one
            // status event to its subscribers, and what goes with a
            // promotion. A status that stands writes nothing.
            ((), next)
        };
        let revision = object.revision();
        // A status the copy moved stands from here: the word is dated
        // behind the registry's write.
        if self
            .registry
            .apply_if_revision(&id, revision, write)
            .is_some()
        {
            self.date_status(&id, revision, dating);
        }
    }

    /// [`Self::copy_status`] for an entry that stands alone: the registry holds
    /// no object under `id`. A status written on the entry's object would
    /// publish its worker's series, so where the table's status differs the
    /// entry takes an object built again from its row in that status. Nothing
    /// is registered or told.
    fn copy_status_alone(&self, store: &MemoryStore, row: WorkerId, id: &ObjectId) {
        let standing = { self.held.read().rows.get(id).cloned() };
        let Some(standing) = standing else {
            return;
        };
        let at = standing.remainder.standing;
        let Some(told) = store.told_status(at.row, at.revision) else {
            return;
        };
        if status(told) == standing.object.status() {
            return;
        }
        let mut read = standing.remainder.row(standing.object.as_ref());
        read.status = told;
        let object = self.build_again(&read);
        let laid = Laid {
            count: host_count::of(&object),
            since: Arc::new(Since::new(object.status(), Instant::now())),
            object,
            ..standing
        };
        self.held.write().replace(row, Some((id.clone(), laid)));
    }

    /// Date the status of the object under `id` behind a status write of the
    /// holder's, under the object's mutation lock, with the status it holds
    /// there ([`mod@super::since`] states the rules). The registry is told no status
    /// and sends no event. Every status the holder writes or tells is dated
    /// here, by [`Self::status_under`] or [`Self::copy_status`].
    pub(super) fn date_status(&self, id: &ObjectId, revision: u64, dating: Dating) {
        let since = {
            let held = self.held.read();
            held.rows.get(id).map(|laid| Arc::clone(&laid.since))
        };
        let Some(since) = since else {
            return;
        };
        let date = |object: &Arc<dyn Worker>| {
            dating(&since, object.status(), Instant::now());
            ((), None)
        };
        self.registry.apply_if_revision(id, revision, date);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/status/tests.rs"]
pub(crate) mod tests;
