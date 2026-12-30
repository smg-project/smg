//! The applier releases the log lock before the holder takes its turn, and the store's write
//! returns first, so no store lock spans a registry write.

#[cfg(feature = "controller")]
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{atomic::Ordering::Release, Arc};

use smg_worker::{identity::basic::BasicWorker, registry::Generation};

use super::{card_labels_changed, leave_whole, status::served, Objects, OldLife, Since};
#[cfg(test)]
use crate::store::RestoredSpec;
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
    /// Returns whether the store took the event.
    pub(crate) fn follow_at(
        &self,
        store: &MemoryStore,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
    ) -> bool {
        let turn = self.turn.lock();
        let out = match (change, row) {
            (MembershipChange::Removed { id }, None) => {
                let mut before = self.row_before(id);
                let told = || store.follow_landed(at, epoch, change, None, before.as_mut());
                let landed = leave_whole(store, &self.leaving, id, told, || self.end(id));
                if landed {
                    self.resume_followed_overload_locked(store);
                }
                landed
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
                let warn_labels = !in_place
                    || self
                        .object_of(row.id)
                        .as_deref()
                        .and_then(|object| object.as_any().downcast_ref::<BasicWorker>())
                        .is_none_or(|standing| card_labels_changed(standing, &row));
                let built = Arc::new(self.built(&row, warn_labels));
                let told = Some(row.clone());
                // The write that takes the old life's row out is counted in `leaving` until the put
                // lays the new object in the old one's place.
                let next_life = matches!(change, MembershipChange::Replaced { .. });
                let old = if next_life {
                    OldLife::HandsOn
                } else {
                    OldLife::Ends
                };
                #[cfg(feature = "controller")]
                let prev_holder_epoch = self.rank_epoch.load(Relaxed) >> 1;
                #[cfg(feature = "controller")]
                let prev_store_rank_epoch = store.rank_epoch();
                #[cfg(feature = "controller")]
                let rank_changed = in_place
                    && before
                        .as_ref()
                        .is_none_or(|old| old.facts.dp_rank != row.facts.dp_rank);
                if next_life {
                    self.leaving.fetch_add(1, Release);
                }
                #[cfg(feature = "controller")]
                if rank_changed {
                    let prev = self.rank_epoch.load(Relaxed);
                    self.rank_epoch.store(prev | 1, Release);
                }
                let landed = store.follow_landed(at, epoch, change, told, before.as_mut());
                let resumed = landed && self.mark_followed_live();
                if landed {
                    #[cfg(feature = "controller")]
                    if rank_changed {
                        let next_store_rank_epoch = store.rank_epoch();
                        if next_store_rank_epoch != prev_store_rank_epoch {
                            let wid = if prev_holder_epoch == prev_store_rank_epoch
                                && next_store_rank_epoch == prev_store_rank_epoch.saturating_add(1)
                            {
                                row.id.0
                            } else {
                                0
                            };
                            self.last_resized_worker.store(wid, Release);
                        } else if prev_holder_epoch != prev_store_rank_epoch {
                            self.last_resized_worker.store(0, Release);
                        }
                    }
                    self.put(&row, built, old);
                }
                #[cfg(feature = "controller")]
                if rank_changed {
                    self.rank_epoch.store(store.rank_epoch() << 1, Release);
                }
                if next_life {
                    self.leaving.fetch_sub(1, Release);
                }
                if resumed {
                    self.reconcile_followed_overload(store, true);
                } else if landed {
                    self.copy_status(store, row.id);
                }
                #[cfg(feature = "controller")]
                self.idle.ask_rescan(landed, row.status);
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
                if landed && !self.resume_followed_overload_locked(store) {
                    self.copy_status(store, id);
                }
                #[cfg(feature = "controller")]
                self.idle.ask_rescan(landed, to);
                landed
            }
            (change, None) => {
                let landed = store.follow_landed(at, epoch, change, None, None);
                if landed {
                    self.resume_followed_overload_locked(store);
                }
                landed
            }
        };
        drop(turn);
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }

    /// The turn prevents replacement on a follower but permits concurrent edits to model cards.
    fn served_by(&self, id: WorkerId) -> Option<Arc<[String]>> {
        let object = self.registry.get(&self.object(id)?)?;
        Some(served(object.as_ref()))
    }

    fn keep_admitted(&self, row: &mut WorkerRow) {
        let stood = self.object(row.id);
        if let Some(stood) = stood.and_then(|object| self.remainder(&object)) {
            row.admitted_at = stood.admitted_at;
        }
    }

    #[cfg(test)]
    pub(crate) fn restore_from(&self, store: &MemoryStore, cut: StoreCheckpoint) -> bool {
        self.restore_from_with(store, cut, |s, c, d| {
            s.restore_handed(c, d, RestoredSpec::None, || {})
        })
        .unwrap_or(false)
    }

    pub(crate) fn restore_from_with<E>(
        &self,
        store: &MemoryStore,
        cut: StoreCheckpoint,
        lay: impl FnOnce(&MemoryStore, StoreCheckpoint, Vec<WorkerRow>) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let turn = self.turn.lock();
        let mut failed = None;
        let landed = self.laid_whole(
            store,
            cut,
            |s, c, d| {
                lay(s, c, d).unwrap_or_else(|e| {
                    failed = Some(e);
                    false
                })
            },
            OldLife::Ends,
        );
        drop(turn);
        #[cfg(feature = "controller")]
        store.drain_keepers();
        failed.map_or(Ok(landed), Err)
    }

    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a gateway's watcher lays its snapshot here")
    )]
    pub(crate) fn watch_from(&self, store: &MemoryStore, mut cut: StoreCheckpoint) -> bool {
        let turn = self.turn.lock();
        self.follow_overload();
        for row in &mut cut.rows {
            self.keep_admitted(row);
        }
        let out = self.laid_whole(store, cut, MemoryStore::watch_handed, OldLife::HandsOn);
        drop(turn);
        #[cfg(feature = "controller")]
        store.drain_keepers();
        out
    }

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
        self.leaving.fetch_add(1, Release);
        #[cfg(feature = "controller")]
        {
            let prev = self.rank_epoch.load(Relaxed);
            self.rank_epoch.store(prev | 1, Release);
        }
        if !door(store, cut, dropped) {
            #[cfg(feature = "controller")]
            self.rank_epoch.store(store.rank_epoch() << 1, Release);
            self.leaving.fetch_sub(1, Release);
            return false;
        }
        self.reconcile(&rows, gone, old);
        #[cfg(feature = "controller")]
        {
            self.last_resized_worker.store(0, Release);
            self.rank_epoch.store(store.rank_epoch() << 1, Release);
        }
        self.leaving.fetch_sub(1, Release);
        for row in rows {
            self.copy_status_dated(store, row.id, Since::anew);
        }
        true
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/standby/tests.rs"]
mod tests;
