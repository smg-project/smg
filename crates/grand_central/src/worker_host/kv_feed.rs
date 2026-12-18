//! Each controller replica and each gateway deciding locally follows its own registry.
//!
//! Rows registered by control call keep the call's event signal even when the active
//! generation reads no index. For discovered rows, `asks_events_under` uses the generation
//! at write time. Changing generations alone does not update a standing stream. A host with
//! its own door must write the row again for a changed signal to take effect.
//!
//! After each generation change the leader rewrites its own discovery rows whose signals
//! changed. Every replica follows those writes. Enable rank 0 last and disable it first so
//! the shared engine stream starts with all ranks' lanes in place.

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock, Weak},
};

use smg_worker::{
    identity::basic::Worker,
    kv_events::{KvEventCollector, PushedLoadSink, SubscriptionKind},
    load::monitor::WorkerMonitor,
    registry::{event::WorkerEvent, Generation, WorkerId, WorkerRegistry},
    worker::ConnectionMode,
};
use tokio::{
    sync::{broadcast::error::RecvError, watch},
    task::{JoinError, JoinSet},
};

use super::{kv_tables::indexed_under, KvHost, Objects};

/// A host's cache-event collector and the worker objects it follows.
pub struct KvFeed<G: Generation> {
    collector: Arc<KvEventCollector<KvHost<G>>>,
    registry: Arc<WorkerRegistry<G>>,
    objects: Arc<Objects<G>>,
    /// The collector holds a separate weak reference to the sink.
    loads: OnceLock<Weak<WorkerMonitor<G>>>,
}

impl<G: Generation> KvFeed<G> {
    /// [`Self::run`] starts the streams. The feed reads no store and indexes nothing without
    /// [`Objects::with_kv_tables`].
    pub fn new(objects: Arc<Objects<G>>) -> Self {
        let registry = Arc::clone(objects.registry());
        let collector = Arc::new(KvEventCollector::new(Arc::new(KvHost::new(Arc::clone(
            &objects,
        )))));
        collector.set_worker_registry(&registry);
        Self {
            collector,
            registry,
            objects,
            loads: OnceLock::new(),
        }
    }

    /// Only the first call counts. Keep the sink alive while it should receive stream records.
    /// It can be the monitor or a host sink that forwards records to the monitor or drops them.
    /// Setting the sink alone opens no streams.
    pub fn set_load_sink<S: PushedLoadSink + 'static>(&self, sink: &Arc<S>) {
        self.collector.set_load_sink(sink);
    }

    /// Call before [`Self::run`] since existing streams stay as is. Only the first call counts.
    /// Unindexed gRPC workers can then stream loads alone if [`WorkerMonitor::loads_wanted`]
    /// returns true. The controller sets this at bind on each replica. Standbys keep these
    /// streams but drop their records until they lead.
    pub fn set_loads_wanted(&self, monitor: &Arc<WorkerMonitor<G>>) {
        let _ = self.loads.set(Arc::downgrade(monitor));
    }

    /// Follow the registry until `stop` is true or either channel closes, then end all streams.
    /// Removals run separately and finish before stream shutdown. A removal panic propagates
    /// when the loop joins its task.
    /// An add runs in the loop. Waiting for a removal at the same address delays later events
    /// and stop. Opening a row still being cleared at a different address waits in the stream
    /// task. On a single-thread runtime that wait can block the loop and stop too. The collector
    /// runs removal notifications on the blocking pool so cleanup can still finish.
    pub async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut told = HashSet::new();
        let mut removals = JoinSet::new();
        // Take events before the whole read so a worker laid during it is heard.
        let mut events = self.registry.subscribe_events();
        self.reconcile(&mut told, &mut removals).await;
        loop {
            let event = tokio::select! {
                _ = stop.wait_for(|stop| *stop) => break,
                event = events.recv() => event,
                Some(ended) = removals.join_next() => {
                    reaped(ended);
                    continue;
                }
            };
            match event {
                Ok(
                    WorkerEvent::Registered { worker_id, worker }
                    | WorkerEvent::Replaced {
                        worker_id,
                        new: worker,
                        ..
                    },
                ) => {
                    self.tell(&worker_id, &worker).await;
                    told.insert(worker.url().to_owned());
                }
                Ok(WorkerEvent::Removed { worker, .. }) => {
                    self.removed(worker.url(), &mut told, &mut removals);
                }
                Ok(WorkerEvent::StatusChanged { .. }) => {}
                Err(RecvError::Lagged(_)) => self.reconcile(&mut told, &mut removals).await,
                Err(RecvError::Closed) => break,
            }
        }
        while let Some(ended) = removals.join_next().await {
            reaped(ended);
        }
        self.collector.stop().await;
    }

    async fn reconcile(&self, told: &mut HashSet<String>, removals: &mut JoinSet<()>) {
        let mut present = HashSet::new();
        let mut workers = self.registry.get_all_with_ids();
        // Order lower ranks first so an engine-shared collector opens rank 0's Events stream before upper ranks join.
        workers.sort_by_key(|(_, worker)| worker.dp_rank());
        for (id, worker) in workers {
            self.tell(&id, &worker).await;
            present.insert(worker.url().to_owned());
        }
        for url in told.difference(&present) {
            self.leave(url, removals);
        }
        *told = present;
    }

    pub(crate) async fn tell(&self, id: &WorkerId, worker: &Arc<dyn Worker>) {
        match self.stream_of(id, worker) {
            Some(kind) => self.collector.on_worker_added(worker, kind).await,
            None => self.collector.on_worker_added_without_stream(worker).await,
        }
    }

    /// Only gRPC streams. The host refuses separate event feeds above rank 0, so those ranks
    /// qualify for load-only streams on the same terms as unindexed rows.
    pub(crate) fn stream_of(
        &self,
        id: &WorkerId,
        worker: &Arc<dyn Worker>,
    ) -> Option<SubscriptionKind> {
        if *worker.connection_mode() != ConnectionMode::Grpc {
            return None;
        }
        // Use the same row facts the holder used to create the lane.
        let indexed = worker.dp_rank().is_none_or(|rank| rank == 0)
            && self
                .objects
                .row_of(id)
                .is_some_and(|row| indexed_under(&row).is_some());
        if indexed {
            return Some(SubscriptionKind::Events);
        }
        self.loads
            .get()
            .and_then(Weak::upgrade)
            .is_some_and(|monitor| monitor.loads_wanted(std::slice::from_ref(worker)))
            .then_some(SubscriptionKind::Loads)
    }

    pub(crate) fn removed(
        &self,
        url: &str,
        told: &mut HashSet<String>,
        removals: &mut JoinSet<()>,
    ) {
        // Reconciliation may already have recorded a replacement at this URL.
        if self.registry.get_by_url(url).is_none() {
            told.remove(url);
        }
        self.leave(url, removals);
    }

    /// The slot lock orders calls per address. An add behind a removal waits for the old task
    /// to end. If the add wins and starts the current registry object's stream, removal spares it.
    fn leave(&self, url: &str, removals: &mut JoinSet<()>) {
        let collector = Arc::clone(&self.collector);
        let url = url.to_owned();
        removals.spawn(async move { collector.on_worker_removed(&url).await });
    }
}

fn reaped(ended: Result<(), JoinError>) {
    if let Some(panic) = ended.err().and_then(|error| error.try_into_panic().ok()) {
        std::panic::resume_unwind(panic);
    }
}

#[cfg(all(test, feature = "controller"))]
#[path = "../../tests/unit/worker_host/kv_feed/tests.rs"]
mod tests;
