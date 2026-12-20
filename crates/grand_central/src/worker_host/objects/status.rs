//! Keep the status read and its report under one object mutation lock so the later read wins; take
//! the store's membership lock inside it, never the reverse.

use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, WorkerId as ObjectId},
    worker::WorkerStatus as ObjectStatus,
};

use super::{
    super::object::{row_status, status},
    host_count, place_of, Laid, Objects, RowRevision, Since,
};
#[cfg(feature = "controller")]
use crate::worker_host::Lead;
use crate::{
    engine::view::WorkerId,
    store::{HealthWrite, LeadWord, MemoryStore},
};

type Moved = Option<(ObjectStatus, ObjectStatus)>;

type Dating = fn(&Since, ObjectStatus, Instant);

/// Read model ids under the object lock before taking the store lock, only for a journal; the
/// standby applier holds the holder's turn instead.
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

    /// A leader raises the row's veto first, so an object-only veto belongs to an ended term.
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

    /// The caller checks its own term: this call supplies neither a leadership check nor a journal
    /// term.
    pub fn connect_row(&self, store: &MemoryStore, row: WorkerId, revision: u64) {
        self.connect_row_under(store, row, revision, LeadWord::FREE);
    }

    pub(crate) fn connect_row_under(
        &self,
        store: &MemoryStore,
        row: WorkerId,
        revision: u64,
        word: LeadWord<'_>,
    ) {
        self.row_status(store, row, revision, word, Write::Connect);
    }

    /// The caller checks its own term: mark `row` draining in the store at `revision`, then its
    /// object; returns whether the object moved to draining.
    pub fn drain_row(&self, store: &MemoryStore, row: WorkerId, revision: u64) -> bool {
        self.drain_row_under(store, row, revision, LeadWord::FREE)
    }

    /// The caller must check its term to distinguish lost leadership from a stale row.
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

    /// If a probe or rebuild report fails, restore the matching row's status under the same lock,
    /// even on loss of leadership; undo a driver's move only if the object still holds its target
    /// status.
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
                    // A rebuild starts clear when thresholds change, so a veto already on the
                    // object came from an intervening report; keep it while the leader still judges
                    // this worker.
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

    fn table_status(store: &MemoryStore, standing: RowRevision) -> Option<ObjectStatus> {
        store
            .told_status(standing.row, standing.revision)
            .map(status)
    }

    pub(super) fn copy_status(&self, store: &MemoryStore, row: WorkerId) {
        self.copy_status_dated(store, row, Since::follow);
    }

    #[inline(never)]
    pub(super) fn copy_status_dated(&self, store: &MemoryStore, row: WorkerId, dating: Dating) {
        let Some(id) = self.object(row) else {
            return;
        };
        let Some(object) = self.registry.get(&id) else {
            self.copy_status_alone(store, row, &id);
            return;
        };
        let copy_overload = self.follows_published_overload();
        let write = |object: &Arc<dyn Worker>| {
            let next = self
                .standing_overload(&id, object)
                .and_then(|(standing, overload)| {
                    let (told, veto) = store.told_health(standing.row, standing.revision)?;
                    if copy_overload {
                        let overloaded = self.overload_from_row(overload, veto);
                        self.registry.set_worker_overloaded(object, overloaded);
                    }
                    Some(status(told))
                });
            ((), next)
        };
        let revision = object.revision();
        if self
            .registry
            .apply_if_revision(&id, revision, write)
            .is_some()
        {
            self.date_status(&id, revision, dating);
        }
    }

    pub(super) fn copy_overload(&self, store: &MemoryStore, row: WorkerId) {
        let Some(id) = self.object(row) else {
            return;
        };
        let Some(object) = self.registry.get(&id) else {
            return;
        };
        let write = |object: &Arc<dyn Worker>| {
            if let Some((standing, overload)) = self.standing_overload(&id, object) {
                if let Some((_, veto)) = store.told_health(standing.row, standing.revision) {
                    let overloaded = self.overload_from_row(overload, veto);
                    self.registry.set_worker_overloaded(object, overloaded);
                }
            }
            ((), None)
        };
        self.registry
            .apply_if_revision(&id, object.revision(), write);
    }

    /// A status written on the entry's object would publish its worker's series, so the entry takes
    /// an object rebuilt from its row instead.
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
        #[cfg(feature = "in-process")]
        let stated = self.stated_of(&standing.remainder, object.as_ref());
        let laid = Laid {
            count: host_count::of(&object),
            since: Arc::new(Since::new(object.status(), Instant::now())),
            object,
            #[cfg(feature = "in-process")]
            stated,
            ..standing
        };
        let displaced = self.held.write().replace(row, Some((id.clone(), laid)));
        self.unstage(displaced.as_ref().map(|old| place_of(&old.object)));
    }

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
