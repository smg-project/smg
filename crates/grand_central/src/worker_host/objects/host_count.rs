//! Never file a lease for a request a guard counts on that object: it would count twice.

#[cfg(feature = "controller")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use smg_worker::{identity::basic::Worker, registry::Generation};
#[cfg(feature = "controller")]
use tokio::sync::Notify;

use super::Objects;
use crate::{
    engine::view::{Session, WorkerId},
    tracking::HostCount,
};

#[cfg(feature = "controller")]
#[derive(Default)]
pub(crate) struct IdleWake {
    pub(crate) armed: AtomicUsize,
    pub(crate) uncounted: AtomicUsize,
    pub(crate) rescan: AtomicBool,
    pub(crate) booked: parking_lot::Mutex<rustc_hash::FxHashSet<WorkerId>>,
    pub(crate) wake: Notify,
}

#[cfg(feature = "controller")]
impl IdleWake {
    pub(crate) fn ask_rescan(&self) {
        self.rescan.store(true, Ordering::SeqCst);
        self.wake.notify_one();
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
        self.0.increment_load();
        #[cfg(feature = "controller")]
        if self.2.uncounted.load(Ordering::SeqCst) != 0
            && self.0.status() == smg_worker::worker::WorkerStatus::Draining
        {
            let mut booked = self.2.booked.lock();
            if self.2.uncounted.load(Ordering::Relaxed) != 0 && booked.insert(self.1) {
                self.2.armed.fetch_add(1, Ordering::SeqCst);
                drop(booked);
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
        let h = self.held.read();
        h.objects.get(&row).map_or(0, |(_, l)| l.count.0.load())
    }

    #[cfg(feature = "controller")]
    pub(crate) fn idle_wake(&self) -> &Arc<IdleWake> {
        &self.idle
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/host_count/tests.rs"]
mod tests;
