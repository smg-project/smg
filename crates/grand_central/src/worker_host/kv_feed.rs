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
    /// A collector over the worker objects `objects`, which opens no stream until [`Self::run`].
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

    /// Only the first call counts; keep the sink alive while it should receive stream records.
    pub fn set_load_sink<S: PushedLoadSink + 'static>(&self, sink: &Arc<S>) {
        self.collector.set_load_sink(sink);
    }

    /// Call before [`Self::run`] since existing streams stay as is; only the first call counts.
    pub fn set_loads_wanted(&self, monitor: &Arc<WorkerMonitor<G>>) {
        let _ = self.loads.set(Arc::downgrade(monitor));
    }

    /// Follows the registry until `stop` is true or either channel closes, then ends all streams.
    pub async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut told = HashSet::new();
        let mut removals = JoinSet::new();
        // Take events before the whole read so a worker laid during it is heard.
        let mut events = self.registry.subscribe_events();
        let mut signals = self.objects.subscribe_event_signals();
        let _ = self.objects.take_signals_reset();
        self.reconcile(&mut told, &mut removals).await;
        loop {
            let event = tokio::select! {
                _ = stop.wait_for(|stop| *stop) => break,
                changed = signals.changed() => if changed.is_ok() { None } else { break },
                event = events.recv() => Some(event),
                Some(ended) = removals.join_next() => {
                    reaped(ended);
                    continue;
                }
            };
            let Some(event) = event else {
                self.reconcile_signals(&mut told, &mut removals).await;
                continue;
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

    async fn reconcile_signals(&self, told: &mut HashSet<String>, removals: &mut JoinSet<()>) {
        let reset = self.objects.take_signals_reset();
        let mut workers = self.registry.get_all_with_ids();
        if !reset.is_empty() {
            let present: HashSet<&str> = workers.iter().map(|(_, w)| w.url()).collect();
            for url in told.iter().filter(|u| !present.contains(u.as_str())) {
                self.leave(url, removals);
            }
            told.retain(|u| present.contains(u.as_str()));
            while let Some(ended) = removals.join_next().await {
                reaped(ended);
            }
        }
        workers.retain(|(_, w)| *w.connection_mode() == ConnectionMode::Grpc);
        workers.sort_by_key(|(_, w)| w.dp_rank());
        for (id, worker) in workers {
            match self.stream_of(&id, &worker) {
                Some(kind) => {
                    if kind == SubscriptionKind::Events && reset.contains(&id) {
                        self.collector.restart_worker_stream(&worker, kind).await;
                    } else {
                        self.collector.on_worker_added(&worker, kind).await;
                    }
                    told.insert(worker.url().to_owned());
                }
                None => self.collector.stop_worker_stream(&worker).await,
            }
        }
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
