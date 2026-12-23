//! Never file a lease for a request a guard counts on that object: it would count twice.

#[cfg(feature = "controller")]
use std::sync::atomic::{self, AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

#[cfg(feature = "controller")]
#[derive(Clone, Copy)]
pub(crate) struct PendingDrain {
    pub(crate) term: u64,
    pub(crate) deadline: Option<std::time::Instant>,
    pub(crate) counted: bool,
}
#[cfg(feature = "controller")]
#[derive(Default)]
pub(crate) struct Drains {
    map: rustc_hash::FxHashMap<WorkerId, PendingDrain>,
    counted: usize,
}
#[cfg(feature = "controller")]
impl Drains {
    fn insert(&mut self, id: WorkerId, mut drain: PendingDrain) {
        if let Some(old) = self.map.get(&id).filter(|o| o.term == drain.term) {
            (drain.deadline, drain.counted) = (old.deadline, old.counted | drain.counted);
        }
        let was = self.map.insert(id, drain).is_some_and(|o| o.counted);
        self.counted = self.counted + usize::from(drain.counted) - usize::from(was);
    }
    pub(crate) fn remove(&mut self, id: WorkerId, term: Option<u64>) {
        let ok = |e: &PendingDrain| term.is_none_or(|t| e.term == t);
        if self.map.get(&id).is_some_and(ok) {
            self.counted -= usize::from(self.map.remove(&id).is_some_and(|e| e.counted));
        }
    }
    fn mark_counted(&mut self, only: Option<WorkerId>, f: impl Fn(WorkerId) -> bool) -> bool {
        let before = self.counted;
        if let Some(e) = only.and_then(|w| self.map.get_mut(&w).filter(|e| !e.counted && f(w))) {
            (e.counted, self.counted) = (true, self.counted + 1);
        } else if only.is_none() {
            for (_, e) in self.map.iter_mut().filter(|(&w, e)| !e.counted && f(w)) {
                (e.counted, self.counted) = (true, self.counted + 1);
            }
        }
        self.counted != before
    }
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(u64) -> bool) -> bool {
        self.map.retain(|_, e| {
            let ok = keep(e.term);
            self.counted -= usize::from(!ok && e.counted);
            ok
        });
        !self.map.is_empty()
    }
    pub(crate) fn next_deadline(&self) -> Option<std::time::Instant> {
        self.map.values().filter_map(|e| e.deadline).min()
    }
    pub(crate) fn take_ready(
        &self,
        at: std::time::Instant,
        idle: impl Fn(WorkerId) -> bool,
    ) -> Result<Vec<(WorkerId, PendingDrain)>, Option<std::time::Instant>> {
        let due = |(&w, &e): (&WorkerId, &PendingDrain)| {
            (e.deadline.is_some_and(|x| at >= x) || (e.counted && idle(w))).then_some((w, e))
        };
        let ready: Vec<_> = self.map.iter().filter_map(due).collect();
        let next = || self.next_deadline();
        (!ready.is_empty()).then_some(ready).ok_or_else(next)
    }
}
#[cfg(feature = "controller")]
#[derive(Default)]
pub(crate) struct IdleWake {
    pub(crate) armed: AtomicUsize,
    pub(crate) uncounted: AtomicUsize,
    pub(crate) rescan: AtomicBool,
    /// Lock order: after `Objects::turn` or a lease-file turn, before `drains`, store, engine, and
    /// `Objects::held`. Nothing reachable from `take_decided` may book (`RwLock` is non-reentrant).
    pub(crate) booking: parking_lot::RwLock<()>,
    drains: parking_lot::Mutex<Drains>,
    pub(crate) wake: tokio::sync::Notify,
}
#[cfg(feature = "controller")]
impl IdleWake {
    fn publish(&self, d: &Drains) -> bool {
        self.armed.store(d.counted, SeqCst);
        self.uncounted.store(d.map.len() - d.counted, SeqCst);
        d.map.len() > d.counted
    }
    pub(crate) fn ask_rescan(&self, landed: bool, status: crate::store::WorkerStatus) {
        if landed && status == crate::store::WorkerStatus::Draining {
            self.rescan.store(true, SeqCst);
            self.wake.notify_one();
        }
    }
    pub(crate) fn read<R>(&self, f: impl FnOnce(&Drains) -> R) -> R {
        f(&self.drains.lock())
    }
    pub(crate) fn edit<R>(&self, f: impl FnOnce(&mut Drains) -> R) -> R {
        let mut d = self.drains.lock();
        let out = f(&mut d);
        self.publish(&d);
        out
    }
    pub(crate) fn arm(
        &self,
        (term, only): (u64, Option<WorkerId>),
        rows: impl IntoIterator<Item = (WorkerId, Option<std::time::Instant>, bool)>,
        busy: impl Fn(WorkerId) -> bool,
    ) {
        let mut d = self.drains.lock();
        for (id, deadline, counted) in rows {
            let e = PendingDrain {
                term,
                deadline,
                counted,
            };
            d.insert(id, e);
        }
        if self.publish(&d) && !only.is_some_and(|w| d.map.get(&w).is_none_or(|e| e.counted)) {
            // Pairs with `ObjectCount::booked` / `update_running_requests_metrics` `SeqCst` fence.
            atomic::fence(SeqCst);
            if d.mark_counted(only, busy) {
                self.publish(&d);
            }
        }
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
        if self.2.uncounted.load(SeqCst) != 0
            && self.0.status() == smg_worker::worker::WorkerStatus::Draining
            && self.2.edit(|d| d.mark_counted(Some(self.1), |_| true))
        {
            self.2.wake.notify_one();
        }
    }

    fn freed(&self) {
        self.0.decrement_load();
        #[cfg(feature = "controller")]
        if self.2.armed.load(SeqCst) != 0 && self.0.load() == 0 {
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
    #[cfg(feature = "controller")]
    pub(super) fn host_count(&self, id: WorkerId, object: &Arc<dyn Worker>) -> Arc<ObjectCount> {
        Arc::new(ObjectCount(Arc::clone(object), id, Arc::clone(&self.idle)))
    }
    #[cfg(not(feature = "controller"))]
    #[expect(clippy::unused_self, reason = "controller")]
    pub(super) fn host_count(&self, _: WorkerId, object: &Arc<dyn Worker>) -> Arc<ObjectCount> {
        Arc::new(ObjectCount(Arc::clone(object)))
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
