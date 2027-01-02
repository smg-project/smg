//! The store is told first and the registry is written behind its yes: the store's write files the
//! member, and a lease is filed on a member alone, the moment a decision picks the worker off the
//! registry.

use std::time::Instant;

use smg_worker::registry::{Generation, WorkerId as ObjectId};

#[cfg(feature = "controller")]
use super::same_thresholds;
use super::{leave_whole, Objects, OldLife};
use crate::{
    engine::view::WorkerId,
    store::{MembershipChange, MemoryStore, Registrant, WorkerFacts, WorkerPatch, WorkerRow},
    worker_host::found::untold_engine_id,
};
#[cfg(feature = "controller")]
use crate::{
    engine::Role,
    worker_host::{members::PreparedAgain, Members},
};

impl<G: Generation> Objects<G> {
    /// Write `facts` registered by `maker` over the row under their key, deciding the change by
    /// `WorkerRow::laid_over`.
    pub fn upsert(
        &self,
        store: &MemoryStore,
        facts: WorkerFacts,
        maker: Registrant,
    ) -> Option<MembershipChange> {
        self.upsert_under(store, facts, maker, None)
    }

    pub(crate) fn upsert_under(
        &self,
        store: &MemoryStore,
        facts: WorkerFacts,
        maker: Registrant,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let turn = self.turn.lock();
        let standing = self.row_under(&facts.key);
        let seen = standing.as_ref().map(|row| row.revision);
        let (change, row) = WorkerRow::laid_over(facts, standing.as_ref(), maker, Instant::now());
        let mut before = standing.and_then(|standing| self.row_before(standing.id));
        let out = self.lay_decided(store, change, &row, seen, before.as_mut(), term);
        drop(turn);
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }

    /// Write `patch` over the row `id` where its object was built at `revision`.
    pub fn patch(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
    ) -> Option<MembershipChange> {
        self.patch_under(store, id, patch, revision, None)
    }

    pub(crate) fn patch_under(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let turn = self.turn.lock();
        let out = self.patch_in_turn(store, id, patch, revision, term);
        drop(turn);
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }

    /// The caller holds the holder's turn.
    fn patch_in_turn(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let mut row = self.guarded(id, revision)?;
        let mut before = self.row_before(id);
        patch.laid_on(&mut row.facts);
        row.revision += 1;
        let change = MembershipChange::Relabelled { id };
        self.lay_decided(store, change, &row, Some(revision), before.as_mut(), term)
    }

    /// Returns the revision the probe's outcome is judged over; `None` where the outcome is stale
    /// or the id moved on an object the holder did not lay.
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
        let out = (|| {
            let _turn = self.turn.lock();
            let standing = self.standing_of(object, &worker)?;
            let unchanged = WorkerPatch::default();
            self.patch_in_turn(
                store,
                standing.row,
                unchanged,
                standing.revision,
                Some(term),
            )?;
            self.registry.get(object).map(|laid| laid.revision())
        })();
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }

    /// Remove the row `id` where its object was built at `revision`.
    pub fn remove(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        revision: u64,
    ) -> Option<MembershipChange> {
        self.remove_under(store, id, revision, None)
    }

    pub(crate) fn remove_under(
        &self,
        store: &MemoryStore,
        id: WorkerId,
        revision: u64,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let out = (|| {
            let _turn = self.turn.lock();
            let mut before = self.row_before(id)?;
            if before.revision != revision {
                return None;
            }
            self.take_decided(store, &mut before, term, &|| true)
        })();
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }
    #[cfg(feature = "controller")]
    pub(crate) fn take_drain(
        &self,
        store: &MemoryStore,
        (id, rev, term, before_deadline): (WorkerId, u64, u64, bool),
        leads: impl Fn() -> bool,
    ) -> Option<MembershipChange> {
        let out = (|| {
            let _turn = self.turn.lock();
            let mut b = self.row_before(id).filter(|b| b.revision == rev)?;
            let _booking = before_deadline.then(|| self.idle.booking.write());
            // Asked here too: a refusal ahead of `leave_whole` raises no `leaving` flag.
            if (before_deadline && self.load_of(id) != 0) || !leads() {
                return None;
            }
            self.take_decided(store, &mut b, Some(term), &leads)
        })();
        store.drain_keepers();
        out
    }

    fn guarded(&self, id: WorkerId, revision: u64) -> Option<WorkerRow> {
        let row = self.row(id)?;
        (row.revision == revision).then_some(row)
    }

    fn lay_decided(
        &self,
        store: &MemoryStore,
        change: MembershipChange,
        row: &WorkerRow,
        seen: Option<u64>,
        before: Option<&mut WorkerRow>,
        term: Option<u64>,
    ) -> Option<MembershipChange> {
        let in_place = matches!(
            change,
            MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. }
        );
        let built = if in_place {
            self.build_in_place(row)
        } else {
            self.build(row)
        };
        #[cfg(feature = "controller")]
        let rethresholded = self
            .object_of(row.id)
            .is_some_and(|old| !same_thresholds(&old, &built));
        // The next life's write is counted in `leaving` from the old object to the new one, since
        // the old object outlives its row for a moment.
        let next_life = matches!(change, MembershipChange::Replaced { .. });
        let old = if next_life {
            OldLife::HandsOn
        } else {
            OldLife::Ends
        };
        let _leaving = match change {
            MembershipChange::Replaced { old, .. } => Some(self.leave(store, &[old])),
            _ => None,
        };
        let told = store.follow_objects(change, Some(row.clone()), seen, before, term, &|| true);
        if told {
            #[cfg(feature = "controller")]
            let _warm = Self::stage_warm(store);
            self.put(row, built, old);
        }
        drop(_leaving);
        if !told {
            return None;
        }
        // A probe's outcome can move the standing object between the store's write and the
        // registry's, so the rule's status is laid on a next life once more.
        if in_place {
            self.tell_row(
                store,
                row.id,
                row.revision,
                term,
                #[cfg(feature = "controller")]
                rethresholded,
            );
        } else if next_life {
            self.copy_status(store, row.id);
        }
        Some(change)
    }

    fn take_decided(
        &self,
        store: &MemoryStore,
        before: &mut WorkerRow,
        term: Option<u64>,
        leads: &dyn Fn() -> bool,
    ) -> Option<MembershipChange> {
        let (id, seen) = (before.id, Some(before.revision));
        let change = MembershipChange::Removed { id };
        let told = || store.follow_objects(change, None, seen, Some(before), term, leads);
        let behind = || self.end(id);
        leave_whole(store, self, id, told, behind).then_some(change)
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn publish_again(&self) {
        let _turn = self.turn.lock();
        self.registry.publish_again();
    }
}

#[cfg(feature = "controller")]
impl Objects<Members> {
    /// Prepares replacement role cells outside registry guards for labelled specs before publishing.
    pub(crate) fn publish_again_for(&self, store: &MemoryStore) {
        let _turn = self.turn.lock();
        let world = store.snapshot();
        let _staged = (world.spec().generation() != 0
            && world.spec().engine().holds_labels()
            && world.front().still_in_force())
        .then(|| {
            let mut prepared = PreparedAgain::default();
            let fleet = self.registry.global_generation();
            if !fleet.members().is_empty() {
                let fleet = self
                    .ready_generation(fleet, || Some(self.registry.global_generation()))
                    .unwrap_or_else(|| self.registry.global_generation());
                let _ = self.lent(&fleet, Role::Single);
                prepared.push(&fleet, &world);
            }
            for model in self.registry.get_models() {
                if let Some(generation) = self.registry.canonical_model_generation(&model) {
                    if !generation.members().is_empty() {
                        prepared.push(&generation, &world);
                    }
                }
            }
            prepared.stage()
        });
        self.registry.publish_again();
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/write/tests.rs"]
pub(super) mod tests;
