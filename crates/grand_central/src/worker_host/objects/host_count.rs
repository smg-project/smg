//! Never file a lease for a request a guard counts on that object: it would count twice.

#[cfg(feature = "controller")]
use std::sync::atomic::{self, AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

#[cfg(feature = "controller")]
pub(crate) type Drain = (u64, Option<std::time::Instant>, bool);
#[cfg(feature = "controller")]
pub(crate) type DrainMap = (rustc_hash::FxHashMap<WorkerId, Drain>, usize);

#[cfg(feature = "controller")]
#[derive(Default)]
pub(crate) struct IdleWake {
    pub(crate) armed: AtomicUsize,
    pub(crate) uncounted: AtomicUsize,
    pub(crate) rescan: AtomicBool,
    pub(crate) booking: parking_lot::RwLock<()>,
    pub(crate) drains: parking_lot::Mutex<DrainMap>,
    pub(crate) wake: tokio::sync::Notify,
}

#[cfg(feature = "controller")]
impl IdleWake {
    pub(crate) fn publish(&self, len: usize, counted: usize) -> bool {
        self.armed.store(counted, Ordering::SeqCst);
        self.uncounted.store(len - counted, Ordering::SeqCst);
        len > counted
    }

    pub(crate) fn ask_rescan(&self) {
        self.rescan.store(true, Ordering::SeqCst);
        self.wake.notify_one();
    }

    pub(crate) fn arm(
        &self,
        only: Option<WorkerId>,
        rows: impl IntoIterator<Item = (WorkerId, Drain)>,
        busy: impl Fn(WorkerId) -> bool,
    ) {
        let (map, n) = &mut *self.drains.lock();
        for (id, e) in rows {
            let was = map.get(&id).is_some_and(|x| x.2);
            let cur = map.entry(id).or_insert(e);
            if cur.0 != e.0 {
                *cur = e;
            }
            cur.2 |= e.2;
            *n = *n + usize::from(cur.2) - usize::from(was);
        }
        if !self.publish(map.len(), *n) || only.is_some_and(|w| map.get(&w).is_none_or(|e| e.2)) {
            return;
        }
        // Pairs with `ObjectCount::booked` / `update_running_requests_metrics` `SeqCst` fence.
        atomic::fence(Ordering::SeqCst);
        let before = *n;
        if let Some(e) = only.and_then(|w| map.get_mut(&w).filter(|_| busy(w))) {
            (e.2, *n) = (true, *n + 1);
        } else if only.is_none() {
            for (&w, e) in &mut *map {
                if !e.2 && busy(w) {
                    (e.2, *n) = (true, *n + 1);
                }
            }
        }
        if *n != before {
            self.publish(map.len(), *n);
        }
    }

    pub(crate) fn disarm(&self, id: WorkerId, term: Option<u64>) {
        let (map, n) = &mut *self.drains.lock();
        if map.get(&id).is_some_and(|e| term.is_none_or(|t| e.0 == t)) {
            *n -= usize::from(map.remove(&id).is_some_and(|e| e.2));
            self.publish(map.len(), *n);
        }
    }

    pub(crate) fn retain(&self, d: &mut DrainMap, mut keep: impl FnMut(u64) -> bool) -> bool {
        d.0.retain(|_, e| {
            let ok = keep(e.0);
            d.1 -= usize::from(!ok && e.2);
            ok
        });
        self.publish(d.0.len(), d.1);
        !d.0.is_empty()
    }
}

/// A lease retains its booking handle until it ends, so it frees the same count even after removal;
/// a replacement that inherits the running state shares that count.
pub(super) struct ObjectCount(
    pub(super) Arc<dyn Worker>,
    #[cfg(feature = "controller")] WorkerId,
    #[cfg(feature = "controller")] Arc<IdleWake>,
);

impl HostCount for ObjectCount {
    fn booked(&self) {
        #[cfg(feature = "controller")]
        let _booking = self.2.booking.read();
        self.0.increment_load();
        #[cfg(feature = "controller")]
        if self.2.uncounted.load(Ordering::SeqCst) != 0
            && self.0.status() == smg_worker::worker::WorkerStatus::Draining
        {
            let mut d = self.2.drains.lock();
            if let Some(e) = d.0.get_mut(&self.1).filter(|e| !e.2) {
                e.2 = true;
                d.1 += 1;
                self.2.publish(d.0.len(), d.1);
                drop(d);
                self.2.wake.notify_one();
            }
        }
    }

    fn freed(&self) {
        self.0.decrement_load();
        #[cfg(feature = "controller")]
        if self.2.armed.load(Ordering::SeqCst) != 0 && self.0.load() == 0 {
            self.2.wake.notify_one();
        }
    }

    fn session_booked(&self, session: Session) {
        let mut text = [0; Session::TEXT_LEN];
        self.0.increment_routing_key_load(session.text(&mut text));
    }

    fn session_freed(&self, session: Session) {
        let mut text = [0; Session::TEXT_LEN];
        self.0.decrement_routing_key_load(session.text(&mut text));
    }
}

impl<G: Generation> Objects<G> {
    #[cfg_attr(
        not(feature = "controller"),
        expect(clippy::unused_self, unused_variables, reason = "controller")
    )]
    pub(super) fn host_count(&self, id: WorkerId, object: &Arc<dyn Worker>) -> Arc<ObjectCount> {
        Arc::new(ObjectCount(
            Arc::clone(object),
            #[cfg(feature = "controller")]
            id,
            #[cfg(feature = "controller")]
            Arc::clone(&self.idle),
        ))
    }

    /// The load counter of `row`'s object, or `None` if none is held; a host that files leases
    /// hands this reader to [`MemoryStore::counted_by`](crate::store::MemoryStore::counted_by).
    pub fn count_of(&self, row: WorkerId) -> Option<Arc<dyn HostCount>> {
        let held = self.held.read();
        let laid = held.objects.get(&row);
        laid.map(|(_, laid)| Arc::clone(&laid.count) as Arc<dyn HostCount>)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn load_of(&self, row: WorkerId) -> usize {
        let held = self.held.read();
        held.objects.get(&row).map_or(0, |(_, l)| l.count.0.load())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/host_count/tests.rs"]
mod tests;
