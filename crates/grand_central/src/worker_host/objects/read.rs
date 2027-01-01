#[cfg(feature = "discovery")]
use std::collections::HashSet;
#[cfg(any(test, feature = "controller"))]
use std::time::Instant;

use parking_lot::MutexGuard;
#[cfg(feature = "discovery")]
use smg_worker::identity::endpoint::EndpointKey;
use smg_worker::registry::Generation;
#[cfg(any(test, feature = "controller"))]
use smg_worker::{identity::basic::Worker, worker::WorkerStatus as ObjectStatus};

use super::{Laid, Objects};
use crate::{
    engine::view::WorkerId,
    store::{memory::Told, MemoryStore, StoreCheckpoint, WorkerRow},
};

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
    /// Code the holder runs inside a turn must not read here: it takes the holder's turn.
    pub fn read_row(&self, id: WorkerId) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row(id)
    }

    /// The key is matched whole: a row registered under an address with its scheme is not found
    /// under the bare address.
    pub fn read_row_under(&self, key: &str) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row_under(key)
    }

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

    /// A snapshot carries the published status and overload veto, while [`Self::read_row`] reads
    /// both from the object, which may have a newer verdict.
    /// `store` must be the one the holder's writes tell: nothing checks the pair.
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
        drop(held);
        drop(turn);
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        (rows, count)
    }

    /// `each` must not read the holder.
    #[cfg(feature = "controller")]
    pub(crate) fn each_zoned(&self, mut each: impl FnMut(&dyn Worker, Option<&str>)) {
        let _turn = self.turn.lock();
        let held = self.held.read();
        for laid in held.rows.values() {
            each(laid.object.as_ref(), laid.remainder.zone.as_deref());
        }
    }

    /// `each` must not read the holder: the objects stay read-locked across every call.
    #[cfg(feature = "controller")]
    pub(crate) fn each_object(&self, mut each: impl FnMut(WorkerId, &dyn Worker)) {
        for (&id, (_, laid)) in &self.held.read().objects {
            each(id, laid.object.as_ref());
        }
    }
    #[cfg(feature = "controller")]
    pub(crate) fn arm_drains(&self, term: u64, due: impl Fn(Option<u32>) -> Option<Instant>) {
        let (_turn, _booking) = (self.turn.lock(), self.idle.booking.write());
        let held = self.held.read();
        let rows = held.objects.iter().filter_map(|(&id, (_, l))| {
            let ok = l.object.status() == ObjectStatus::Draining
                && l.remainder.maker == crate::store::Registrant::Control;
            ok.then(|| (id, due(l.remainder.drain_settle_secs), l.count.0.load() > 0))
        });
        let rows: Vec<_> = rows.collect();
        drop(held);
        self.idle.arm(term, rows);
    }

    /// Resolves `urls` (or all standing workers) filtered by `model`, returning `(urls, ids)`.
    #[cfg(feature = "controller")]
    pub(crate) fn flush_targets(
        &self,
        urls: &[String],
        model: Option<&str>,
    ) -> (Vec<String>, Vec<WorkerId>) {
        use rustc_hash::FxHashSet;
        use smg_worker::registry::worker_model_ids;
        let serves = |w| model.is_none_or(|m| worker_model_ids(w).iter().any(|id| id == m));
        if urls.is_empty() {
            let held = self.held.read();
            return held
                .objects
                .iter()
                .filter(|(_, (_, l))| serves(&l.object))
                .map(|(&id, (_, l))| (l.object.url().to_owned(), id))
                .unzip();
        }
        let mut seen = FxHashSet::default();
        let found: Vec<_> = urls
            .iter()
            .filter(|u| seen.insert(u.as_str()))
            .map(|u| (u.as_str(), self.registry.get_id_by_url_or_reservation(u)))
            .collect();
        let held = self.held.read();
        let (mut seen_ids, mut out, mut ids) = (FxHashSet::default(), Vec::new(), Vec::new());
        for (url, oid) in found {
            match oid.and_then(|id| held.rows.get(&id)) {
                Some(l) if serves(&l.object) && seen_ids.insert(l.remainder.standing.row) => {
                    ids.push(l.remainder.standing.row);
                    out.push(l.object.url().to_owned());
                }
                Some(_) => {}
                None => out.push(url.to_owned()),
            }
        }
        (out, ids)
    }

    /// Runs `after` under the holder's turn with `acc` populated from standing discovery rows
    /// (under each canonical key of `endpoints`, ranks included) after dropping `held`.
    /// Neither `visit` nor `after` may call the holder: both run inside its turn.
    #[cfg(feature = "discovery")]
    pub(crate) fn with_discovery_workers<T>(
        &self,
        endpoints: &HashSet<EndpointKey>,
        mut acc: T,
        mut visit: impl FnMut(&mut T, &EndpointKey, &dyn Worker),
        after: impl FnOnce(T),
    ) {
        let _turn = self.turn.lock();
        let held = self.held.read();
        for key in endpoints {
            for row in held.by_endpoint.get(key).into_iter().flatten() {
                if let Some((_, laid)) = held.objects.get(row) {
                    visit(&mut acc, key, laid.object.as_ref());
                }
            }
        }
        drop(held);
        after(acc);
    }

    #[cfg(feature = "discovery")]
    pub(crate) fn discovery_records_at(&self, endpoint: &EndpointKey) -> Vec<WorkerRow> {
        let _turn = self.turn.lock();
        let held = self.held.read();
        let rows = held.by_endpoint.get(endpoint).into_iter().flatten();
        rows.filter_map(|row| held.objects.get(row))
            .map(|(_, laid)| laid.remainder.row(laid.object.as_ref()))
            .collect()
    }

    /// `read` runs under the entries' lock and in no turn: it must not ask the holder. It is handed
    /// the instant only where the object stands in the status last dated ([`Self::date_status`]);
    /// the object can move behind this read, so `read` tells the instant only beside what that
    /// status states of the object.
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

    fn told_turn(&self, store: &MemoryStore) -> (MutexGuard<'_, ()>, Told) {
        let turn = self.turn.lock();
        let told = store.told();
        (turn, told)
    }

    /// It takes no turn: a door's read and the holder's write ask it inside theirs.
    pub(super) fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.row_of(&self.object(id)?)
    }

    pub(super) fn row_before(&self, id: WorkerId) -> Option<WorkerRow> {
        self.row_before_of(&self.object(id)?)
    }

    pub(super) fn row_under(&self, key: &str) -> Option<WorkerRow> {
        let object = self.registry.get_id_by_url_or_reservation(key)?;
        self.row_of(&object)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/read/tests.rs"]
mod tests;
