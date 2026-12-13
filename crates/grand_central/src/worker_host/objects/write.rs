//! The holder's write side: a leader's write of a row is decided over the
//! worker objects, and the store follows it.
//!
//! A door hands the holder a registration's facts, a patch, or a removal.
//! The holder takes its turn and decides over the row read back from the
//! object that stands ([`Objects::row_of`]), by the rule every writer of a
//! row decides by. It builds the object of the row the change leaves,
//! tells the store the decided change ([`MemoryStore::follow_objects`]),
//! and puts the object in the registry. So the object a write leaves
//! stands when the write returns. The store is handed the row before every
//! change over a standing row too ([`Objects::row_before`]).
//!
//! The store is told first, and the registry is written behind its yes.
//! The store's write files the member, and a lease is filed on a member
//! alone, the moment a decision picks the worker off the registry. A
//! removal's object leaves the registry behind the store's word too. So
//! does the old object of a key's next life: the registry's write lays the
//! next life's object in its place. A build cannot fail, so the store is
//! never told a change whose object was not built.
//!
//! So an object that leaves outlives its row for a moment, which the
//! holder counts ([`Objects::leaving`]). The moment lasts until the
//! registry's removal makes a ready worker not ready, which it does under
//! the worker's own lock and ahead of taking the object out. A status call
//! can hold that lock. For a key's next life the moment lasts until the
//! registry's replacement, which hands the old object's running state to
//! the one laid in its place. The object counts each lease that stands on it
//! until that lease ends, so a rule that places by the fewest requests
//! reads them on it. A decision under a world that lists the worker takes
//! it under that world's vetoes and is filed as any member's is. Its lease
//! steps the object's count while the holder holds the object, and no
//! count behind the object's end.
//!
//! A write the store does not take answers `None`. The object built for a
//! registration or a patch is dropped, and the objects stand as they
//! stood. The registry tells no event.
//!
//! A door's write names the term its call was admitted under
//! ([`Objects::upsert_under`]). A host's own write names no term.
//!
//! A removal's two steps run under one catch ([`leave_whole`]). No line
//! between the store's yes and the object's end returns early or unwraps a
//! result.
//!
//! A patch writes the whole row read back from the object, including any
//! new KV transfer id or changed models. A running window alone advances
//! the row without replacing the worker that owns the load stream.
//!
//! A row changed in place lays an object that keeps the standing one's KV
//! transfer engine state ([`Objects::build_in_place`]). A key's next life
//! is built from its own registration, with cells of its own. It is laid
//! in its old life's place all the same, with that object's running state
//! ([`OldLife::HandsOn`]): the requests that still run on the address
//! count on it, and its breaker stands.
//!
//! A status is the object's word ([`mod@super::status`]). A row changed in
//! place keeps the status its table holds, and the holder tells the store
//! the status of the object laid in the standing one's place. A key's next
//! life starts in the status the rule hands on from the object that stood,
//! and its object is built in it. The object it is laid in the place of
//! hands it its own status and its probe counts with the running state.
//! So a next life that starts pending is admitted anew in the registry's
//! own write, under the lock of its replacement: its probes are counted
//! anew, and it reads pending unless a drain marks it
//! ([`OldLife::HandsOnAnew`]). The holder lays the rule's status on the
//! next life once more behind the replacement, as the store's word.

use std::{sync::atomic::Ordering::Release, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, WorkerId as ObjectId},
    workflow::DP_WIDTH_LABELS,
};
use tracing::warn;

use super::{leave_whole, same_thresholds, Objects, OldLife};
use crate::{
    engine::view::WorkerId,
    store::{
        MembershipChange, MemoryStore, Reachability, Registrant, WorkerFacts, WorkerPatch,
        WorkerRow,
    },
    worker_host::{
        found::untold_engine_id,
        membership_writer::awaits_connect,
        object::{dial_address, runtime},
        WindowSource,
    },
};

impl WindowSource {
    /// A registration may predate the last probe. Keep its latest count
    /// only for the same engine, incarnation and rank share.
    fn carry_count(self, before: Option<&WorkerRow>, row: &mut WorkerRow) -> bool {
        if self == Self::Registration || row.maker != Registrant::Control {
            return false;
        }
        let same = before.filter(|old| {
            old.id == row.id
                && dial_address(&old.facts) == dial_address(&row.facts)
                && (old.facts.engine_kind == row.facts.engine_kind
                    || runtime(&old.facts.engine_kind) == runtime(&row.facts.engine_kind))
                && old.facts.dp_size == row.facts.dp_size
                && old.facts.dp_rank == row.facts.dp_rank
                && DP_WIDTH_LABELS
                    .iter()
                    .all(|&key| old.facts.labels.get(key) == row.facts.labels.get(key))
        });
        if self == Self::Engine || same.is_none() {
            row.facts.max_running = same.and_then(|old| old.facts.max_running);
        }
        same.is_some()
    }

    fn install(
        self,
        row: &WorkerRow,
        same_share: bool,
        previous: Option<&dyn Worker>,
        worker: &dyn Worker,
    ) {
        let prior = previous.and_then(Worker::runtime_state);
        if self == Self::Registration
            || row.maker != Registrant::Control
            || row.facts.reachable_from != Reachability::Any
            || worker.metadata().running_window.is_some()
        {
            if let Some(runtime) = prior {
                runtime.follow_window(worker.running_window());
            }
            return;
        }
        if same_share {
            let was_labelled = previous.is_some_and(|old| old.metadata().running_window.is_some());
            if prior.is_some_and(|state| state.reads_engine_window())
                || (self == Self::Patch && !was_labelled)
            {
                return;
            }
        }
        if let Some(runtime) = worker.runtime_state() {
            runtime.request_engine_window();
        }
    }
}

impl<G: Generation> Objects<G> {
    /// Lay a registration's `facts`, by `maker`, over the object that
    /// stands under their key, by the one rule every writer of a row
    /// decides by. The change it made, or `None` where `store` did not take
    /// it: another writer moved the row under the call.
    ///
    /// A row changed in place gets a new object in the standing one's
    /// place, under its id in the registry and with its running state. So
    /// does a key's next life, whose row takes a new id: the requests that
    /// still run on the address count on its object, and its breaker
    /// stands.
    ///
    /// One of a host's write calls ([`Objects`]): its caller asks its term
    /// itself, so the call hands the store no term.
    pub fn upsert(
        &self,
        store: &MemoryStore,
        facts: WorkerFacts,
        maker: Registrant,
    ) -> Option<MembershipChange> {
        self.upsert_under(store, facts, maker, None, WindowSource::Registration)
    }

    /// [`Self::upsert`] under `term`, the term its caller's write is made
    /// under, for a caller whose term can end while the write waits. The
    /// term goes to the store's journal with the row's event, ahead of
    /// every move of the store's tables. Where the store has left it,
    /// nothing is written and the objects stand as they stood.
    pub(crate) fn upsert_under(
        &self,
        store: &MemoryStore,
        facts: WorkerFacts,
        maker: Registrant,
        term: Option<u64>,
        window: WindowSource,
    ) -> Option<MembershipChange> {
        let _turn = self.turn.lock();
        let standing = self.row_under(&facts.key);
        let (change, row) = WorkerRow::laid_over(facts, standing.as_ref(), maker, Instant::now());
        let seen = standing.map(|row| (row.id, row.revision));
        self.lay_decided(store, change, row, seen, term, window)
    }

    /// Write `patch` over the row `id` where its object was built at
    /// `revision`. The change it made, or `None` where the row moved or
    /// left, or `store` did not take the write.
    ///
    /// One of a host's write calls ([`Objects`]), under no term.
    pub fn patch(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
    ) -> Option<MembershipChange> {
        self.patch_under(store, id, patch, revision, None)
    }

    /// [`Self::patch`] under `term`, as [`Self::upsert_under`] takes one.
    pub(crate) fn patch_under(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let _turn = self.turn.lock();
        self.patch_in_turn(store, id, revision, term, |facts| patch.laid_on(facts))
    }

    fn patch_in_turn(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        revision: u64,
        term: Option<u64>,
        update: impl FnOnce(&mut WorkerFacts),
    ) -> Option<MembershipChange> {
        let mut row = self.guarded(id, revision)?;
        update(&mut row.facts);
        row.revision += 1;
        let change = MembershipChange::Relabelled { id };
        self.lay_decided(
            store,
            change,
            row,
            Some((id, revision)),
            term,
            WindowSource::Patch,
        )
    }

    /// Write the row of the object under `object` again where the KV
    /// transfer engine id in force on the object is not the one it was
    /// built with. A health loop read the engine's id again, behind its
    /// probe of the object at `revision`, the object's own. A patch that
    /// changes nothing writes the row, under `term`, and lays an object
    /// built with the id in force in the standing one's place.
    ///
    /// The revision of the object the probe's outcome is judged over: the
    /// one asked of where the id stands, and the laid object's where the
    /// row was written. The write and the read of the object it laid are
    /// one turn of the holder, so the revision names no other writer's
    /// object. So the store's log tells a row's id ahead of the status the
    /// same probe gives.
    ///
    /// `None` where the outcome is a stale one: another object stands
    /// under the id by now, or the id moved and the store did not take the
    /// write. The next probe that passes asks again. `None` too where the
    /// id moved on an object the holder did not lay, as a host's own
    /// registered worker. No row is its to write, and no object built of a
    /// row takes its place.
    pub(crate) fn tell_engine_id(
        &self,
        store: &MemoryStore,
        object: &ObjectId,
        revision: u64,
        term: u64,
    ) -> Option<u64> {
        let worker = self.registry.get(object)?;
        if worker.revision() != revision {
            return None;
        }
        if untold_engine_id(worker.as_ref()).is_none() {
            return Some(revision);
        }
        let _turn = self.turn.lock();
        let standing = self.standing_of(object, &worker)?;
        self.patch_in_turn(store, standing.row, standing.revision, Some(term), |_| {})?;
        self.registry.get(object).map(|laid| laid.revision())
    }

    /// An engine may have restarted while this replica was on standby.
    /// Take each row and its worker together so a replacement cannot
    /// inherit the previous worker's choice to read the engine.
    #[cfg(feature = "controller")]
    pub(crate) fn refresh_engine_facts(&self) {
        use smg_worker::worker::{ConnectionMode, WorkerType};

        let _turn = self.turn.lock();
        for (id, worker) in self.registry.get_all_with_ids() {
            if let Some(row) = self.remainder(&id) {
                row.request_engine_window(worker.as_ref());
            }
            let spec = &worker.metadata().spec;
            let pairs = matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode);
            let over_grpc = spec.connection_mode == ConnectionMode::Grpc;
            if pairs && over_grpc && spec.kv_connector.is_some() {
                worker.set_kv_engine_id_confirmed(false);
            }
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn follow_windows(&self) {
        // A snapshot from the next leader may already have landed.
        let _turn = self.turn.lock();
        for (id, worker) in self.registry.get_all_with_ids() {
            if let Some(row) = self.remainder(&id) {
                row.follow_window(worker.as_ref());
            }
        }
    }

    /// Return the worker revision after publishing a changed window, or
    /// `None` if the probe is stale or the store refused the write.
    pub(crate) fn publish_window(
        &self,
        store: &MemoryStore,
        object: &ObjectId,
        revision: u64,
        term: u64,
    ) -> Option<u64> {
        let worker = self.registry.get(object)?;
        if worker.revision() != revision {
            return None;
        }
        let Some(runtime) = worker.runtime_state() else {
            return Some(revision);
        };
        let Some(window) = runtime.engine_window(revision) else {
            return Some(revision);
        };
        if !self.remainder(object)?.window_changed(window.count()) {
            return Some(revision);
        }
        let _turn = self.turn.lock();
        let standing = self.standing_of(object, &worker)?;
        let mut before = self.row_before_of(object)?;
        // With checks off, registration still needs this revision to mark the worker ready.
        if awaits_connect(&before) {
            return Some(revision);
        }
        if untold_engine_id(worker.as_ref()).is_some() {
            let window = runtime.engine_window(revision)?.count();
            self.patch_in_turn(
                store,
                standing.row,
                standing.revision,
                Some(term),
                |facts| {
                    facts.max_running = window;
                },
            )?;
            return self.registry.get(object).map(|laid| laid.revision());
        }

        // This lock orders the write with load reports and status changes.
        let (written, _) = self.registry.apply_if_revision(object, revision, |_| {
            let Some(window) = runtime.engine_window(revision) else {
                return (false, None);
            };
            if before.facts.max_running == window.count() {
                return (true, None);
            }
            let mut row = before.clone();
            row.facts.max_running = window.count();
            row.revision += 1;
            let change = MembershipChange::Relabelled { id: row.id };
            let written = store.follow_objects(
                change,
                Some(row.clone()),
                Some(before.revision),
                Some(&mut before),
                Some(term),
            );
            if written {
                self.restate(&row);
            }
            (written, None)
        })?;
        written.then_some(revision)
    }

    /// Remove the row `id` where its object was built at `revision`.
    /// `store` is told, then the object leaves the registry. The change it
    /// made, or `None` where the row moved or left, or `store` did not take
    /// the write: the object then stands as it stood.
    ///
    /// One of a host's write calls ([`Objects`]), under no term.
    pub fn remove(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        revision: u64,
    ) -> Option<MembershipChange> {
        self.remove_under(store, id, revision, None)
    }

    /// [`Self::remove`] under `term`, as [`Self::upsert_under`] takes one.
    /// A removal the store refuses for its term leaves its object as it
    /// stood ([`Self::take_decided`]).
    pub(crate) fn remove_under(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        revision: u64,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let _turn = self.turn.lock();
        let mut before = self.row_before(id)?;
        if before.revision != revision {
            return None;
        }
        self.take_decided(store, &mut before, term)
    }

    /// The row `id` as its object and what stands beside it state it,
    /// where the object was built at `revision`.
    fn guarded(&self, id: WorkerId, revision: u64) -> Option<WorkerRow> {
        let row = self.row(id)?;
        (row.revision == revision).then_some(row)
    }

    /// The store checks the previous row and revision before the new object
    /// enters the registry. A fenced write and its status updates require
    /// the store to lead the given term.
    fn lay_decided(
        &self,
        store: &MemoryStore,
        change: MembershipChange,
        mut row: WorkerRow,
        seen: Option<(WorkerId, u64)>,
        term: Option<u64>,
        window: WindowSource,
    ) -> Option<MembershipChange> {
        let mut before = seen.and_then(|(id, _)| self.row_before(id));
        let revision = seen.map(|(_, revision)| revision);
        // A change in place lays its object in the standing one's place,
        // with that object's KV transfer engine state.
        let in_place = matches!(
            change,
            MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. }
        );
        let same_share = window.carry_count(before.as_ref(), &mut row);
        let built = if in_place {
            self.build_in_place(&row)
        } else {
            self.build(&row)
        };
        let standing = self.object_of(row.id);
        let rethresholded = standing.is_some_and(|old| !same_thresholds(&old, &built));
        // A key's next life takes its old life's row out with the store's
        // write, and the put lays its object in the place of that life's,
        // with its running state: the write is counted from the one to the
        // other ([`Self::leaving`]).
        let next_life = matches!(change, MembershipChange::Replaced { .. });
        let old = if next_life {
            OldLife::HandsOn
        } else {
            OldLife::Ends
        };
        if next_life {
            self.leaving.fetch_add(1, Release);
        }
        let told = store.follow_objects(change, Some(row.clone()), revision, before.as_mut(), term);
        if told {
            let previous = seen.and_then(|(id, _)| self.object_of(id));
            window.install(&row, same_share, previous.as_deref(), built.as_ref());
            if window == WindowSource::Engine
                && !in_place
                && !row.facts.health.probes
                && built.max_running_requests().is_none()
            {
                warn!(
                    worker = ?row.id,
                    "No running window yet. Set max_running_requests or max_num_seqs to supply one"
                );
            }
            self.put(&row, built, old);
        }
        if next_life {
            self.leaving.fetch_sub(1, Release);
        }
        if !told {
            return None;
        }
        // The object's status leads. One laid in the place of its row's own
        // took the standing object's there, and the table is told it. A new
        // object is built in the status its row starts in. A key's next
        // life took the standing object's status with the running state,
        // or reads pending by the registry's own write where it starts
        // pending. The status the rule handed on, which the table holds,
        // is laid on it once more: a probe's outcome can have moved the
        // standing object between the store's write and the registry's.
        if in_place {
            self.tell_row(store, row.id, row.revision, term, rethresholded);
        } else if next_life {
            self.copy_status(store, row.id);
        }
        Some(change)
    }

    /// The decided removal of `row`, read back in the holder's turn: the
    /// store is told, and the object leaves the registry behind its yes
    /// ([`leave_whole`]). Where the store does not take the removal, the
    /// object is not touched. The same object stands under the same id in
    /// the registry, with its running state and its status. The lane its
    /// row holds in the host's KV tables keeps what it holds. The store is
    /// handed `before`, the row the removal takes out
    /// ([`Self::row_before`]). `term` is the term the removal is made
    /// under, where its caller names one: a removal the store refuses for
    /// that term is one it does not take.
    fn take_decided(
        &self,
        store: &MemoryStore,
        before: &mut WorkerRow,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let (id, seen) = (before.id, Some(before.revision));
        let change = MembershipChange::Removed { id };
        let told = || store.follow_objects(change, None, seen, Some(before), term);
        let behind = || self.end(id);
        leave_whole(store, &self.leaving, id, told, behind).then_some(change)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/write/tests.rs"]
pub(super) mod tests;
