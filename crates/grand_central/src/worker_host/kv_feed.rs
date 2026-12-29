use std::{
    collections::{BTreeMap, HashMap, HashSet},
    mem,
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

/// Lower ranks go first, so an engine-shared collector opens rank 0's Events stream before upper
/// ranks join.
type Changes = BTreeMap<(Option<usize>, String), Change>;

/// The stream changes that wait for a task of their engine, by its address.
#[derive(Default)]
struct Waiting {
    changes: HashMap<String, Changes>,
    /// Engines with a first change, or whose task ended.
    ready: Vec<String>,
}

struct Change {
    id: WorkerId,
    worker: Arc<dyn Worker>,
    ask: Ask,
}

/// Of two changes that wait for one worker, the greater does the work of both.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Ask {
    /// A worker registered or replaced.
    Told,
    /// Its signals moved, so a running stream may change its kind.
    Signals,
    /// Its events went off and on again, so its stream starts anew.
    Reset,
}

/// A host's cache-event collector and the worker objects it follows.
pub struct KvFeed<G: Generation> {
    collector: Arc<KvEventCollector<KvHost<G>>>,
    registry: Arc<WorkerRegistry<G>>,
    objects: Arc<Objects<G>>,
    /// The collector holds a separate weak reference to the sink.
    loads: Arc<OnceLock<Weak<WorkerMonitor<G>>>>,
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
            loads: Arc::default(),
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
    /// Each engine's changes run in one task at a time, so a slow teardown holds up its engine alone.
    pub async fn run(&self, mut stop: watch::Receiver<bool>) {
        let feed = Arc::new(Self {
            collector: Arc::clone(&self.collector),
            registry: Arc::clone(&self.registry),
            objects: Arc::clone(&self.objects),
            loads: Arc::clone(&self.loads),
        });
        let mut told = HashSet::new();
        let mut removals = JoinSet::new();
        let (mut waiting, mut running) = (Waiting::default(), HashSet::new());
        let mut changes = JoinSet::new();
        // Take events before the whole read so a worker laid during it is heard.
        let mut events = self.registry.subscribe_events();
        let mut signals = self.objects.subscribe_event_signals();
        let _ = self.objects.take_signals_reset();
        self.reconcile(&mut told, &mut removals, &mut waiting);
        loop {
            for engine in mem::take(&mut waiting.ready) {
                if running.contains(&engine) {
                    continue;
                }
                if let Some(started) = waiting.changes.remove(&engine) {
                    running.insert(engine.clone());
                    let feed = Arc::clone(&feed);
                    changes.spawn(async move {
                        feed.apply(started).await;
                        engine
                    });
                }
            }
            let event = tokio::select! {
                _ = stop.wait_for(|stop| *stop) => break,
                changed = signals.changed() => if changed.is_ok() { None } else { break },
                event = events.recv() => Some(event),
                Some(ended) = removals.join_next() => {
                    reaped(ended);
                    continue;
                }
                Some(ended) = changes.join_next() => {
                    if let Some(engine) = reaped(ended) {
                        running.remove(&engine);
                        waiting.ready.push(engine);
                    }
                    continue;
                }
            };
            let Some(event) = event else {
                self.reconcile_signals(&mut told, &mut waiting);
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
                    told.insert(worker.url().to_owned());
                    self.note(&mut waiting, worker_id, worker, Ask::Told);
                }
                Ok(WorkerEvent::Removed { worker, .. }) => {
                    self.removed(worker.url(), &mut told, &mut removals);
                }
                Ok(WorkerEvent::StatusChanged { .. }) => {}
                Err(RecvError::Lagged(_)) => {
                    self.reconcile(&mut told, &mut removals, &mut waiting);
                }
                Err(RecvError::Closed) => break,
            }
        }
        drop(signals);
        let _ = self.objects.take_signals_reset();
        while let Some(ended) = changes.join_next().await {
            reaped(ended);
        }
        while let Some(ended) = removals.join_next().await {
            reaped(ended);
        }
        self.collector.stop().await;
    }

    /// Leaves out a worker that the registry no longer holds: its event may be read behind a pass over
    /// the registry, whose change of the current worker must stay.
    fn note(&self, waiting: &mut Waiting, id: WorkerId, worker: Arc<dyn Worker>, ask: Ask) {
        if !self.registry.is_current_handle(&worker) {
            return;
        }
        let engine = worker.base_url().to_owned();
        // An engine that has changes is in `ready` already, or its running task puts it there.
        let changes = waiting.changes.entry(engine).or_insert_with_key(|engine| {
            waiting.ready.push(engine.clone());
            Changes::new()
        });
        let place = (worker.dp_rank(), worker.url().to_owned());
        let ask = changes
            .get(&place)
            .map_or(ask, |before| before.ask.max(ask));
        changes.insert(place, Change { id, worker, ask });
    }

    fn reconcile(
        &self,
        told: &mut HashSet<String>,
        removals: &mut JoinSet<()>,
        waiting: &mut Waiting,
    ) {
        let mut present = HashSet::new();
        for (id, worker) in self.registry.get_all_with_ids() {
            present.insert(worker.url().to_owned());
            self.note(waiting, id, worker, Ask::Told);
        }
        for url in told.difference(&present) {
            self.leave(url, removals);
        }
        *told = present;
    }

    fn reconcile_signals(&self, told: &mut HashSet<String>, waiting: &mut Waiting) {
        let reset = self.objects.take_signals_reset();
        for (id, worker) in self.registry.get_all_with_ids() {
            if *worker.connection_mode() == ConnectionMode::Grpc {
                told.insert(worker.url().to_owned());
                let ask = if reset.contains(&id) {
                    Ask::Reset
                } else {
                    Ask::Signals
                };
                self.note(waiting, id, worker, ask);
            }
        }
    }

    async fn apply(&self, changes: Changes) {
        for Change { id, worker, ask } in changes.into_values() {
            if ask == Ask::Told || *worker.connection_mode() != ConnectionMode::Grpc {
                self.tell(&id, &worker).await;
                continue;
            }
            // Read once and passed as is: read again under the slot lock, an off-then-on reload
            // in between would keep the old stream after its reset was already taken.
            let desired = self.stream_of(&id, &worker);
            #[cfg(all(test, feature = "controller"))]
            tests::after_desired_read(worker.url());
            if desired == Some(SubscriptionKind::Events) && ask == Ask::Reset {
                self.collector
                    .restart_worker_stream(&worker, SubscriptionKind::Events)
                    .await;
            } else {
                self.collector.reconcile_worker(&worker, |_| desired).await;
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

fn reaped<T>(ended: Result<T, JoinError>) -> Option<T> {
    match ended.map_err(JoinError::try_into_panic) {
        Ok(done) => Some(done),
        Err(Ok(panic)) => std::panic::resume_unwind(panic),
        Err(Err(_)) => None,
    }
}

#[cfg(all(test, feature = "controller"))]
#[path = "../../tests/unit/worker_host/kv_feed/tests.rs"]
mod tests;
