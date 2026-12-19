//! The lifecycle of the workers' KV event subscriptions: one task a worker,
//! started by an add and ended by a removal, each under the slot lock. What
//! an events subscription feeds is the host's ([`KvEventHost`]).

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, OnceLock, Weak,
};

use futures::FutureExt as _;
use tokio::{
    sync::{broadcast, oneshot, watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, error, info};

use super::{
    port::KvEventSink,
    roster::EngineRoster,
    slots::Slots,
    subscription::{Backoff, KvEventFeed, PushedLoadSink, Rounds, SubscriptionKind},
};
use crate::{
    common_proto::KvEventBatch,
    identity::{basic::Worker, endpoint::Endpoint},
    metrics::writers::Metrics,
    registry::{Generation, WorkerRegistry},
    runtime::WorkerRuntime,
    worker::ConnectionMode,
    UNKNOWN_MODEL_ID,
};

/// Outcome of [`KvEventHost::open_stream`].
pub enum KvEventOpen<S: KvEventSink> {
    Feed(KvEventFeed<S>),
    /// Current worker that the sink has no place for: run a loads-only
    /// stream, and ask for it again as places of its model free.
    LoadsOnly,
    /// Start no stream for this registration, and end its loads-only one.
    Skip,
}

/// What the collector asks of the side its events subscriptions feed. A
/// loads-only subscription calls none of it.
pub trait KvEventHost: Send + Sync + 'static {
    /// The sink a worker's events subscription feeds.
    type Sink: KvEventSink<Batch = KvEventBatch> + 'static;
    /// What an add hands the task it starts.
    type Ticket: Send + 'static;

    /// An events subscription of `model` is added for `worker`, reopened
    /// after a relay failure once the task has called `removed` on the old
    /// feed, or asked for again behind a `LoadsOnly` answer.
    ///
    /// Called under the slot lock, which orders it against
    /// [`model_left`](Self::model_left): it must not wait, and it must not
    /// call the collector.
    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) -> Self::Ticket;

    /// The task opens the worker's place in the sink ahead of its first round,
    /// and again behind each later [`Self::enroll`] (a reopen, or a refusal
    /// asked again). Through the default [`Self::open_stream`], `None` ends the
    /// task: the host has said why and counted it, and the slot stays taken
    /// until removal or re-registration.
    fn open(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<Self::Sink>>;

    /// Same as [`Self::open`], distinguishing [`KvEventOpen::LoadsOnly`] from
    /// [`KvEventOpen::Skip`]. The default maps `None` to `Skip`; a host
    /// overrides it to return `LoadsOnly` for a current worker it cannot index.
    fn open_stream(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> KvEventOpen<Self::Sink> {
        self.open(ticket, worker, model)
            .map_or(KvEventOpen::Skip, KvEventOpen::Feed)
    }

    /// Another `Events` worker of `engine` (the carrier's `Worker::base_url()`)
    /// joined an active `Events` stream. Called under the slot lock: must not
    /// do I/O or call the collector (may briefly acquire a sink row lock).
    /// Returns `true` when the host needs the engine stream restarted to resync.
    fn enroll_member(&self, _engine: &str, _worker: &Arc<dyn Worker>, _model: &str) -> bool {
        false
    }

    /// An `Events` member of `engine` (the carrier's `Worker::base_url()`) left
    /// while other members keep the stream alive. Runs on the blocking pool
    /// under the sink removal concurrency bound.
    fn remove_member(&self, _engine: &str, _worker_url: &str) {}
    /// The model's last events subscription is gone: no slot of the model
    /// is left, active or held by a removal still under way. Told once each
    /// time the model's slots go to none.
    ///
    /// Called under the slot lock like [`enroll`](Self::enroll), by whoever
    /// frees the subscription's slot: it must not wait, and it must not
    /// call the collector. Neither a stop nor a dropped collector calls
    /// it: what the host keeps for a model is then the host's to clear.
    fn model_left(&self, _model: &str) {}
}

/// The lifecycle of the workers' KV event subscriptions: one task a worker,
/// started by an add and ended by a removal, each under the slot lock. What
/// an events subscription feeds is the host's.
pub struct KvEventCollector<H: KvEventHost> {
    host: Arc<H>,
    /// Per-worker subscription slots: worker_url → the live subscription, or
    /// the reservation a removal leaves until the old task has cleaned up.
    /// Beside a live subscription a slot holds its member, the worker object
    /// the stream was started for.
    /// One mutex over the map, so a slot is read and replaced on one turn;
    /// tasks hold a `Weak` reference so dropping the collector drops the map
    /// and closes their shutdown channels even if `Drop::try_lock` contends.
    worker_handles: Arc<Mutex<Slots<Slot>>>,
    /// Where the load records on the event streams go (`KvEventBatch.load`):
    /// the load monitor, which treats them as polls. Weak: the two are
    /// peers in their host, neither owns the other.
    load_sink: OnceLock<Weak<dyn PushedLoadSink>>,
    /// The registry whose object under a URL an add starts a stream for:
    /// `on_worker_added` reads it under the slot lock. Weak like the load
    /// sink, a peer in the host. Unset in a collector built alone (the
    /// tests), which holds every object.
    worker_registry: OnceLock<Weak<dyn WorkerLookup>>,
    /// Set by [`Self::stop`] and never cleared: a stopped collector starts
    /// no subscription. Written and read under the slot lock, so an add
    /// finds it on the turn that would have started its task.
    stopped: AtomicBool,
    /// Says each place the sink has let go: its model, and a mark. A task
    /// whose open the host answered `LoadsOnly` listens, and the one that
    /// sets the mark of a place of its model asks the host again.
    freed_places: broadcast::Sender<(Arc<str>, Arc<AtomicBool>)>,
}

/// The freed places a listener may fall behind before it is told only that
/// it lagged: it then asks the host again whatever the places were.
const FREED_PLACES_KEPT: usize = 64;

/// The registry as the collector holds it: it asks one thing of it, the
/// worker registered under a URL. Such a holder reads no generation, so it
/// names no value of the registry's host.
trait WorkerLookup: Send + Sync {
    /// The worker registered under `url`, as [`WorkerRegistry::get_by_url`]
    /// reads it.
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>>;
}

impl<G: Generation> WorkerLookup for WorkerRegistry<G> {
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        Self::get_by_url(self, url)
    }
}

/// A worker URL's slot in the subscription map.
enum Slot {
    Active(WorkerSubscription),
    /// The URL's old task has been told to shut down and is telling the sink
    /// that the worker left. A sink may hand a URL its existing place until
    /// that cleanup has released it, so a subscription opened in this window
    /// would write under the old place and lose its blocks to the cleanup;
    /// `on_worker_added` waits for the old task to end instead.
    Removing(Reservation),
}

/// What a removal leaves in a URL's slot until the old task has ended.
///
/// The task lifts it itself at the end of its exit path
/// ([`KvEventCollector::lift_turn`]), and `done` closes when the task
/// is gone for any reason (an abort, a panic past its guard). Nothing about
/// it depends on the `on_worker_removed` future living on: the registry's
/// removal step runs it under a timeout, and a cleanup waiting on the
/// removal permits can outlast that; a reservation only the remover could
/// lift would then hold every later add of the URL for good. A task that
/// had made its own lift turn before its removal began leaves no
/// reservation: the removal frees the slot on the turn that finds it
/// ([`KvEventCollector::begin_removal`]). One that never reaches its lift
/// (an abort, a panic past its guard) leaves the reservation to the
/// remover after its wait, and to the URL's next add where that remover
/// went first ([`KvEventCollector::lift_reservation`]).
struct Reservation {
    /// The subscription the reservation belongs to; a task lifts only its own.
    id: u64,
    /// Closes when the task has ended.
    done: watch::Receiver<()>,
    /// The subscription's model and kind: whoever lifts the reservation
    /// tells the host when the model's last events subscription went with
    /// it.
    model_id: String,
    kind: SubscriptionKind,
    /// Shared runtime whose KV subscription flags clear when this slot retires.
    runtime: Option<Weak<WorkerRuntime>>,
}

/// Tracks a single worker's subscription state.
struct WorkerSubscription {
    /// Tells this subscription from a later one under the same URL.
    id: u64,
    handle: JoinHandle<()>,
    model_id: String,
    kind: SubscriptionKind,
    /// Shared runtime whose KV subscription flags clear when this slot retires.
    runtime: Option<Weak<WorkerRuntime>>,
    /// Signals the subscription task to shut down gracefully. On exit the
    /// task tells the sink the worker left, and the sink drops what it
    /// holds of the worker.
    shutdown_tx: oneshot::Sender<()>,
    /// Closes when the task has ended; a removal moves it into the
    /// reservation it leaves in the slot.
    done: watch::Receiver<()>,
    /// The task has made its own lift turn and found this slot active: it
    /// writes nothing more, and only its channel is still to close. Set
    /// under the slot lock, where a removal's first turn reads it.
    ended: bool,
}

/// Ids for [`WorkerSubscription`]s, unique within the process.
static NEXT_SUBSCRIPTION_ID: AtomicU64 = AtomicU64::new(1);

impl<H: KvEventHost> KvEventCollector<H> {
    /// A collector with no subscription, for the host given.
    pub fn new(host: Arc<H>) -> Self {
        Self {
            host,
            worker_handles: Arc::new(Mutex::new(Slots::default())),
            load_sink: OnceLock::new(),
            worker_registry: OnceLock::new(),
            stopped: AtomicBool::new(false),
            freed_places: broadcast::channel(FREED_PLACES_KEPT).0,
        }
    }

    /// Route the load records on every worker's event stream to `sink`
    /// (once; a later call is ignored): the worker monitor, or a sink of
    /// the host's own. The collector holds it weakly, and the caller keeps
    /// it alive ([`PushedLoadSink`]).
    pub fn set_load_sink<S: PushedLoadSink + 'static>(&self, sink: &Arc<S>) {
        let sink: Weak<S> = Arc::downgrade(sink);
        let _ = self.load_sink.set(sink);
    }

    /// Have the add read the registry before it stops or starts a stream
    /// (once; a later call is ignored): a worker the registry no longer
    /// holds under its URL gets none. The host sets it where it wires the
    /// load sink; a collector without one holds every object.
    pub fn set_worker_registry<G: Generation>(&self, registry: &Arc<WorkerRegistry<G>>) {
        let registry = Arc::downgrade(registry);
        let _ = self.worker_registry.set(registry);
    }

    /// Whether the registry still holds this object under its URL, by
    /// address (the vtable is no part of the identity). With no registry
    /// to ask, every object is held.
    fn still_held(&self, worker: &Arc<dyn Worker>) -> bool {
        let Some(registry) = self.worker_registry.get().and_then(Weak::upgrade) else {
            return true;
        };
        registry
            .get_by_url(worker.url())
            .is_some_and(|held| std::ptr::addr_eq(Arc::as_ptr(&held), Arc::as_ptr(worker)))
    }

    /// The object the registry holds under `url`. `None` with no registry
    /// to ask, which leaves a removal unconditional.
    fn held_under(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.worker_registry
            .get()
            .and_then(Weak::upgrade)?
            .get_by_url(url)
    }

    /// Start a worker's stream: its KV events into the host's sink
    /// (`Events`), or its load records alone (`Loads`), on a background task
    /// that subscribes over server-streaming gRPC. Either way the records on
    /// the stream reach the load sink. A second call for the object already
    /// streaming is a no-op. A call with another object under an active URL
    /// restarts the stream for it: a re-registration replaced the worker in
    /// place (an upsert of a changed spec, a replacement by id, a label
    /// refresh; the host calls this at each, for the object the registry
    /// holds), and the records on the stream must reach that object, since
    /// the load snapshot fences the pushed loads of any other object out and
    /// its receipts suppress the poll of the URL. The restart waits for the
    /// old task to end; a caller whose timeout drops this call in that wait
    /// leaves the removal to the old task's own exit path and the URL
    /// without a stream until the next add, the worker's next registration
    /// or label refresh.
    ///
    /// The add reads the registry it was given (`set_worker_registry`)
    /// under the slot lock on every turn, before it stops a stream for
    /// another object and before it inserts the new one, so a worker the
    /// registry no longer holds (removed, or replaced again while the add
    /// waited for an old task to end) gets no stream, and a stream another
    /// object has under the URL is left to it. The registry's removal
    /// changes the registry before it reaches this lock: a read here sees
    /// the removal, or the removal finds the slot this add inserts. A
    /// collector without a registry holds every object. A stopped
    /// collector starts nothing: the add reads that on the same turns.
    pub async fn on_worker_added(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        let url = worker.url().to_string();
        // An empty model id is keyed as `UNKNOWN_MODEL_ID`.
        let model_id = Self::normalize_model_id(worker.model_id());

        // Direct ZMQ supplies load records only.
        if *worker.connection_mode() == ConnectionMode::Http
            || (*worker.connection_mode() == ConnectionMode::Zmq
                && kind == SubscriptionKind::Events)
        {
            debug!(worker_url = %Endpoint::redacted_str(&url), mode = %worker.connection_mode(), "non-gRPC worker, skipping KV event subscription");
            return;
        }

        let mut handles = loop {
            let mut handles = self.worker_handles.lock().await;
            // Under the slot lock, on every turn: a stopped collector starts
            // nothing, so no task begins behind the stop that would have
            // ended it.
            if self.stopped.load(Ordering::Relaxed) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream from a stopped collector");
                return;
            }
            // Under the slot lock, on every turn: an object the registry no
            // longer holds gets no stream, and a stream another object has
            // under the URL is not stopped for it.
            if !self.still_held(worker) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream for a worker the registry no longer holds");
                return;
            }
            // A stream started for another object under this URL, which the
            // registry has replaced: take it out of the slot on this same turn
            // of the lock (a removal by URL after the lock could take a stream
            // a concurrent add started in between; the reservation left here
            // makes that add wait instead), stop it and await its end outside
            // the lock, and start one for the object given, on the next turn.
            // Dropped in that wait, this add leaves the slot to the old task
            // (the reservation lifts itself) and starts nothing.
            if matches!(handles.get(&url), Some(Slot::Active(_))) && !handles.holds(&url, worker) {
                let stale = Self::begin_removal(&mut handles, &self.host, &url);
                drop(handles);
                info!(worker_url = %Endpoint::redacted_str(&url), "Restarting KV event subscription for a re-registered worker");
                if let Some(sub) = stale {
                    self.finish_removal(&url, sub).await;
                }
                continue;
            }
            let (reserved, mut done) = match handles.get(&url) {
                Some(Slot::Active(_)) => {
                    debug!(worker_url = %Endpoint::redacted_str(&url), "KV event subscription already active, skipping");
                    return;
                }
                Some(Slot::Removing(reservation)) => (reservation.id, reservation.done.clone()),
                None => break handles,
            };
            // The previous subscription for this URL is still leaving the
            // sink: open it again only once its task has ended.
            if done.has_changed().is_err() {
                // The task is gone without lifting its reservation (it was
                // aborted or panicked past its guard, and no remover lifted
                // behind it): nothing is left to wait for. The reservation
                // is lifted here as its task would have lifted it, the gauge
                // lowered and the host told of the model's last events
                // subscription, before its successor starts, whose answer
                // owns the gauge from here.
                Self::lift_reservation(&mut handles, &self.host, &url, reserved);
                break handles;
            }
            drop(handles);
            // Nothing is ever sent on the channel; this returns at its close.
            let _ = done.changed().await;
        };

        handles.join(&url, worker, model_id, kind);
        Self::spawn_slot_task(
            &mut handles,
            &self.worker_handles,
            &self.host,
            self.load_sink.get().cloned(),
            &self.freed_places,
            &url,
        );
    }

    /// Start the stream that the slot under `key` wants ([`Slots::wants`])
    /// and put its task in the slot, which has none, under the slot lock the
    /// caller holds. The arguments are what a subscription's task holds too:
    /// nothing else of the collector is read.
    fn spawn_slot_task(
        handles: &mut Slots<Slot>,
        slots: &Arc<Mutex<Slots<Slot>>>,
        host: &Arc<H>,
        load_sink: Option<Weak<dyn PushedLoadSink>>,
        freed_places: &broadcast::Sender<(Arc<str>, Arc<AtomicBool>)>,
        key: &str,
    ) {
        debug_assert!(handles.get(key).is_none(), "the slot has a task already");
        let Some((kind, worker, model_id)) = handles.wants(key) else {
            return;
        };
        let url = worker.url().to_string();
        debug_assert_eq!(key, url, "the task finds its slot under its carrier's URL");
        // A loads-only stream feeds nothing of the host's: the host hears of
        // the model with its first events subscription.
        let ticket = match kind {
            SubscriptionKind::Events => Some(host.enroll(&worker, &model_id)),
            SubscriptionKind::Loads => None,
        };
        // The worker's integrity series exist before its stream does.
        Metrics::init_kv_event_series(&url);
        let runtime = worker.runtime_state();
        if let Some(state) = &runtime {
            state.init_kv_event_stats(kind == SubscriptionKind::Events);
        }
        let runtime = runtime.as_ref().map(Arc::downgrade);

        let worker_url = url.clone();
        let host = Arc::clone(host);

        info!(
            worker_url = %Endpoint::redacted_str(&url),
            model_id = %model_id,
            ?kind,
            "Starting KV event subscription"
        );

        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (done_tx, done) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let loop_model_id = model_id.clone();
        let slots = Arc::downgrade(slots);
        let freed_places = freed_places.clone();

        #[expect(
            clippy::disallowed_methods,
            reason = "KV event collector: runs for the lifetime of the worker, \
                      handle is stored and graceful shutdown is sent on removal"
        )]
        let handle = tokio::spawn(async move {
            // The task writes for the worker after the loop has returned it
            // (the panic counter, the gauge `lift_turn` lowers). It
            // keeps a handle on the worker through those writes: the series
            // store forgets a removed address once no handle on its workers
            // is left, and a write for the address by name alone after that
            // would recreate its series.
            let writer = Arc::clone(&worker);
            // Catch panics here so they surface when they happen — a bare
            // JoinError would only be observed at worker removal, leaving the
            // sink silently without this worker's events until then.
            let opener = &host;
            let task_slots = &slots;
            let mut shutdown_rx = shutdown_rx;
            let result = std::panic::AssertUnwindSafe(async move {
                let mut next_ticket = ticket;
                let mut feed = None;
                let mut backoff = Backoff::new();
                let roster = EngineRoster::single_cell(&worker);
                let say_freed =
                    || drop(freed_places.send((Arc::from(loop_model_id.as_str()), Arc::default())));
                loop {
                    // A refused task listens from ahead of its open: a place
                    // that frees behind the host's answer is not missed.
                    let mut refused = None;
                    if let Some(ticket) = next_ticket.take() {
                        let freed = freed_places.subscribe();
                        match opener.open_stream(ticket, &worker, &loop_model_id) {
                            KvEventOpen::Feed(opened) => feed = Some(opened),
                            KvEventOpen::LoadsOnly => refused = Some(freed),
                            KvEventOpen::Skip => return,
                        }
                    }
                    let rounds = Rounds::subscription_loop(
                        Arc::clone(&worker),
                        worker_url.clone(),
                        Arc::clone(&roster),
                        feed.take(),
                        loop_model_id.clone(),
                        &mut shutdown_rx,
                        load_sink.clone(),
                        &mut backoff,
                        say_freed,
                    );
                    if let Some(mut freed) = refused {
                        let place = Self::open_at_a_freed_place(
                            &mut freed,
                            say_freed,
                            task_slots,
                            opener,
                            &worker,
                            &loop_model_id,
                            id,
                        );
                        tokio::pin!(place);
                        // Its loads alone until the host opens its place.
                        let mut opened = tokio::select! {
                            biased;
                            _ = rounds => None,
                            opened = &mut place => Some(opened),
                        };
                        // The rounds ended by themselves: the engine streams no
                        // loads alone, and the place is waited for with no stream.
                        if opened.is_none() && !shutdown_rx.is_terminated() {
                            opened = tokio::select! {
                                biased;
                                _ = &mut shutdown_rx => None,
                                opened = place => Some(opened),
                            };
                        }
                        feed = opened.flatten();
                        if feed.is_none() {
                            return;
                        }
                        continue;
                    }
                    if !rounds.await {
                        return;
                    }
                    let Some(slots) = task_slots.upgrade() else {
                        return;
                    };
                    next_ticket = {
                        let handles = slots.lock().await;
                        if !matches!(
                            handles.get(&worker_url),
                            Some(Slot::Active(sub)) if sub.id == id
                        ) {
                            return;
                        }
                        Some(opener.enroll(&worker, &loop_model_id))
                    };
                    drop(slots);
                    if !matches!(
                        shutdown_rx.try_recv(),
                        Err(oneshot::error::TryRecvError::Empty)
                    ) {
                        return;
                    }
                }
            })
            .catch_unwind()
            .await;
            if let Err(payload) = result {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .map(String::from)
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "(non-string panic)".into());
                error!(
                    worker_url = %Endpoint::redacted_str(writer.url()),
                    panic.message = %msg,
                    ?kind,
                    "KV event subscription task panicked; this worker's stream \
                     no longer feeds routing"
                );
                Metrics::record_kv_event_subscription_failure(writer.url(), "panic");
            }
            if let Some(slots) = slots.upgrade() {
                Self::lift_turn(&slots, &host, &writer, id).await;
            }
            // The task's last write is made: the worker may go.
            drop(writer);
            // Closes `done` last: an add waiting on it finds the slot free.
            drop(done_tx);
        });

        handles.insert(
            key.to_string(),
            Slot::Active(WorkerSubscription {
                id,
                handle,
                model_id,
                kind,
                runtime,
                shutdown_tx,
                done,
                ended: false,
            }),
        );
    }

    /// A refused task's wait for a place in the sink. For a freed place of
    /// its model that no other listener has asked for, it enrolls the worker
    /// again under the slot lock, as a reopen does, and asks the host to
    /// open: the feed, once the host opens one. Refused again it waits on.
    /// Skipped, it says the place again and returns `None`: the task ends.
    /// Once the slot is no longer the task's it waits for the shutdown.
    async fn open_at_a_freed_place(
        freed: &mut broadcast::Receiver<(Arc<str>, Arc<AtomicBool>)>,
        say_freed: impl FnOnce(),
        slots: &Weak<Mutex<Slots<Slot>>>,
        host: &H,
        worker: &Arc<dyn Worker>,
        model: &str,
        id: u64,
    ) -> Option<KvEventFeed<H::Sink>> {
        loop {
            let asked = match freed.recv().await {
                Ok((of_model, _)) if *of_model != *model => continue,
                Ok((_, asked)) => Some(asked),
                // A listener that lagged cannot name the places it missed.
                Err(broadcast::error::RecvError::Lagged(_)) => None,
                Err(broadcast::error::RecvError::Closed) => break,
            };
            let ticket = {
                let Some(slots) = slots.upgrade() else { break };
                let handles = slots.lock().await;
                if !matches!(handles.get(worker.url()), Some(Slot::Active(sub)) if sub.id == id) {
                    break;
                }
                // One listener asks for a place, and the one that marks it asks.
                if asked.is_some_and(|asked| asked.swap(true, Ordering::Relaxed)) {
                    continue;
                }
                host.enroll(worker, model)
            };
            // The collector was dropped under the enroll: open nothing.
            if slots.strong_count() == 0 {
                break;
            }
            match host.open_stream(ticket, worker, model) {
                KvEventOpen::Feed(feed) => return Some(feed),
                KvEventOpen::LoadsOnly => {}
                KvEventOpen::Skip => {
                    say_freed();
                    return None;
                }
            }
        }
        std::future::pending().await
    }

    /// The task's own lift turn: its last turn of the slot lock, at the end
    /// of its exit path. Behind a removal, once the sink has heard that the
    /// worker left, it lifts the URL's reservation if it is this task's (a
    /// later subscription under the URL has its own) and tells the host
    /// when the model's last events subscription went with it. The task
    /// does this itself, since a caller may drop `on_worker_removed` before
    /// the task has ended. A task that ended on its own finds its slot
    /// still `Active` and marks it ended: the removal that comes frees the
    /// slot on its first turn, whether or not the task's channel has closed
    /// by then. A slot `stop` took is gone, and a later subscription's is
    /// left as it is. `worker` is the removed worker itself, which the task
    /// holds through the write made here (see the task in
    /// [`Self::spawn_slot_task`]).
    async fn lift_turn(slots: &Mutex<Slots<Slot>>, host: &H, worker: &Arc<dyn Worker>, id: u64) {
        let mut handles = slots.lock().await;
        match handles.get_mut(worker.url()) {
            Some(Slot::Active(sub)) if sub.id == id => sub.ended = true,
            _ => Self::lift_reservation(&mut handles, host, worker.url(), id),
        }
    }

    /// Lift the reservation `id` under `worker_url`, if it still stands
    /// there: free the slot, lower the worker's gauge, and tell the host
    /// when the model's last events subscription went with it
    /// ([`KvEventHost::model_left`]). The caller holds the slot lock.
    /// Whoever finds the subscription's task ended behind its reservation
    /// calls it: the task at its own end, the remover after its wait (an
    /// aborted task, or one that panicked past its guard, lifted nothing),
    /// and an add that finds the reservation's task gone.
    fn lift_reservation(handles: &mut Slots<Slot>, host: &H, worker_url: &str, id: u64) {
        if !matches!(handles.get(worker_url), Some(Slot::Removing(held)) if held.id == id) {
            return;
        }
        // The slot was read as this reservation just above, under the lock
        // the caller holds: the `else` is never taken.
        let Some(Slot::Removing(held)) = handles.remove(worker_url) else {
            return;
        };
        Self::subscription_gone(
            handles,
            host,
            worker_url,
            &held.model_id,
            held.kind,
            held.runtime.as_ref(),
        );
    }

    /// A subscription's task has ended and its slot is free: lower the
    /// worker's gauge, clear its runtime subscription flags, and tell the host
    /// when the model's last events subscription went with it. The caller
    /// holds the slot lock.
    fn subscription_gone(
        handles: &Slots<Slot>,
        host: &H,
        worker_url: &str,
        model_id: &str,
        kind: SubscriptionKind,
        runtime: Option<&Weak<WorkerRuntime>>,
    ) {
        // A backend without KV events is no longer a blind spot once its
        // worker has left: lowered here, under the slot lock and only by
        // whoever freed this subscription's slot, so a re-add of the URL
        // that follows the removal cannot see its fresh gauge reset by a
        // stale caller, and a caller that dropped `on_worker_removed` early
        // does not leave it raised.
        Metrics::set_kv_events_unavailable(worker_url, false);
        if let Some(state) = runtime.and_then(Weak::upgrade) {
            state.clear_kv_event_subscription();
        }
        // Under the slot lock, which `on_worker_added` holds from its
        // `enroll` to its insert: an add of the model racing with this is
        // either counted below (its slot is already in) or enrolls after the
        // host has heard that the model left.
        if kind != SubscriptionKind::Events {
            return;
        }
        // A reservation counts until it is lifted: its task may still feed
        // the sink, and its own lift tells the host if it is the last.
        let last_of_model = !handles.values().any(|slot| {
            let (other_kind, other_model) = match slot {
                Slot::Active(other) => (other.kind, &other.model_id),
                Slot::Removing(other) => (other.kind, &other.model_id),
            };
            other_kind == SubscriptionKind::Events && other_model == model_id
        });
        if last_of_model {
            host.model_left(model_id);
        }
    }

    /// Stop the KV event subscription for a worker.
    ///
    /// Sends a graceful shutdown signal. The subscription task tells the
    /// sink the worker left, and the sink drops what it holds of the worker;
    /// that cleanup can be CPU-bound, so it runs on the bounded blocking pool
    /// rather than a Tokio runtime worker. A write made here once the task is
    /// gone (the join error, the gauge of a task that ended before the
    /// removal) is made under the caller's handle on the removed worker,
    /// which the host's removal holds through this call.
    ///
    /// A host calls it after the registry let the worker go. A registration
    /// under the same URL in between holds a new object, and its add may
    /// have restarted the stream for it: that stream is the new object's
    /// and stays, read under the slot lock as the add side reads the
    /// registry; its own removal ends it. The stream of any other object,
    /// the removed one's or an older one's, ends here.
    pub async fn on_worker_removed(&self, worker_url: &str) {
        let subscription = {
            let mut handles = self.worker_handles.lock().await;
            if let Some(Slot::Active(_)) = handles.get(worker_url) {
                if self
                    .held_under(worker_url)
                    .is_some_and(|held| handles.holds(worker_url, &held))
                {
                    debug!(worker_url = %Endpoint::redacted_str(worker_url), "KV event stream left to the worker the registry holds under the URL");
                    return;
                }
            }
            Self::begin_removal(&mut handles, &self.host, worker_url)
        };

        let Some(sub) = subscription else {
            return;
        };
        self.finish_removal(worker_url, sub).await;
    }

    /// A worker that streams nothing, in place of one that did: the stream
    /// a former object has under the URL ends here, as `on_worker_added`
    /// restarts it for an object with a kind. Nothing else on the replace
    /// path stops it, and its records would keep reaching the replaced
    /// object. The checks are the restart's, under the slot lock: a worker
    /// the registry no longer holds changes nothing (the URL's stream is the
    /// business of whatever holds the URL), and a stream started for this
    /// object stays, as it does for an add with another kind. The stop and
    /// its wait run outside the lock, and only the removal's own reservation
    /// is left, so an add that follows starts afresh.
    pub async fn on_worker_added_without_stream(&self, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        let stale = {
            let mut handles = self.worker_handles.lock().await;
            if !self.still_held(worker) {
                debug!(worker_url = %Endpoint::redacted_str(url), "no KV event stream to end for a worker the registry no longer holds");
                return;
            }
            if !matches!(handles.get(url), Some(Slot::Active(_))) || handles.holds(url, worker) {
                return;
            }
            Self::begin_removal(&mut handles, &self.host, url)
        };
        if let Some(sub) = stale {
            info!(worker_url = %Endpoint::redacted_str(url), "Ending the KV event subscription of a replaced worker: its successor streams nothing");
            self.finish_removal(url, sub).await;
        }
    }

    /// Under the slot lock: the URL's active subscription taken out. One
    /// whose task still runs leaves its reservation in the slot, for the
    /// adds that come before the task has ended. One whose task has made
    /// its own lift turn (the slot is marked ended), or is gone with its
    /// channel closed, leaves none: that task lifts nothing more, so the
    /// slot is freed on this turn, as a lift frees it, and a caller that
    /// goes away after this turn leaves nothing behind. `None` for an
    /// empty slot or a removal already under way.
    fn begin_removal(
        handles: &mut Slots<Slot>,
        host: &H,
        worker_url: &str,
    ) -> Option<WorkerSubscription> {
        match handles.remove(worker_url) {
            Some(Slot::Active(sub)) => {
                // The slot's member, the worker of the same URL, goes with its stream.
                handles.leave(worker_url, worker_url);
                if sub.ended || sub.done.has_changed().is_err() {
                    Self::subscription_gone(
                        handles,
                        host,
                        worker_url,
                        &sub.model_id,
                        sub.kind,
                        sub.runtime.as_ref(),
                    );
                    return Some(sub);
                }
                handles.insert(
                    worker_url.to_string(),
                    Slot::Removing(Reservation {
                        id: sub.id,
                        done: sub.done.clone(),
                        model_id: sub.model_id.clone(),
                        kind: sub.kind,
                        runtime: sub.runtime.clone(),
                    }),
                );
                Some(sub)
            }
            Some(removing @ Slot::Removing(_)) => {
                // Another removal of the same URL is already under way.
                handles.insert(worker_url.to_string(), removing);
                None
            }
            None => None,
        }
    }

    /// Outside the lock: the taken subscription told to stop and awaited to
    /// its end, then its reservation lifted where it still stands.
    async fn finish_removal(&self, worker_url: &str, sub: WorkerSubscription) {
        info!(worker_url = %Endpoint::redacted_str(worker_url), "Stopping KV event subscription");
        // Signal graceful shutdown: the task tells the sink the worker left.
        let _ = sub.shutdown_tx.send(());
        // The task lifts the reservation on its own (`lift_turn`); this
        // wait is for the caller, who has the worker out of the sink on
        // return. A caller that drops the future here leaves the lift to
        // the task and loses the join error below. Panics are caught inside
        // the task; a JoinError here (abort or a panic that escaped the
        // guard) must still be surfaced, not discarded.
        let id = sub.id;
        if let Err(e) = sub.handle.await {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                error = %e,
                "KV event subscription task failed"
            );
            Metrics::record_kv_event_subscription_failure(worker_url, "join_error");
        }
        // A task that ends on the shutdown signal lifts its reservation in
        // its own cleanup (`lift_turn`). One that did not reach
        // that step (an abort, a panic past its guard) left the
        // reservation in place: lifted here, under the slot lock and only
        // while the reservation is still this subscription's. A caller
        // dropped at this lock leaves it to the URL's next add. Behind a
        // task that had made its own lift turn before the removal began
        // nothing is left to lift: the first turn freed the slot. A
        // successor under the URL owns the gauge from its add on.
        let mut handles = self.worker_handles.lock().await;
        Self::lift_reservation(&mut handles, &self.host, worker_url, id);
    }

    /// Stop every subscription, for good. The active tasks are told to stop
    /// and awaited, and the task of a removal under way is awaited too: on
    /// return no task of the collector runs, and an add that comes later,
    /// or that was waiting for a turn of the slot lock, starts none. What
    /// the host keeps for a model is the host's to clear: a stop tells it
    /// of no model.
    pub async fn stop(&self) {
        let (subscriptions, leaving) = {
            let mut handles = self.worker_handles.lock().await;
            // Under the lock, ahead of the slots taken below: an add on a
            // later turn finds the mark.
            self.stopped.store(true, Ordering::Relaxed);
            let mut active = Vec::new();
            let mut leaving = Vec::new();
            for (url, slot) in handles.drain() {
                match slot {
                    Slot::Active(sub) => active.push((url, sub)),
                    // The task behind a removal under way lifts its own
                    // reservation: the stop waits for its end below.
                    Slot::Removing(reserved) => {
                        leaving.push(reserved.done.clone());
                        handles.insert(url, Slot::Removing(reserved));
                    }
                }
            }
            (active, leaving)
        };

        if !subscriptions.is_empty() {
            info!(
                count = subscriptions.len(),
                "Stopping all KV event subscriptions"
            );
            for (url, sub) in subscriptions {
                debug!(worker_url = %Endpoint::redacted_str(&url), "Stopping KV event subscription");
                let _ = sub.shutdown_tx.send(());
                if let Err(e) = sub.handle.await {
                    error!(
                        worker_url = %Endpoint::redacted_str(&url),
                        error = %e,
                        "KV event subscription task failed"
                    );
                    Metrics::record_kv_event_subscription_failure(&url, "join_error");
                }
            }
        }
        // Nothing is ever sent on a reservation's channel: each wait returns
        // when its task has ended.
        for mut done in leaving {
            let _ = done.changed().await;
        }
    }

    /// The ids under a URL's slot: the active subscription's, or the
    /// reservation's of a removal under way.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn slot_ids(&self, worker_url: &str) -> (Option<u64>, Option<u64>) {
        let handles = self.worker_handles.lock().await;
        Self::ids_under(&handles, worker_url)
    }

    /// Whether the task under a URL's slot has ended: `true` too for an
    /// empty slot, `false` while a removal is under way.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn task_ended(&self, worker_url: &str) -> bool {
        match self.worker_handles.lock().await.get(worker_url) {
            Some(Slot::Active(sub)) => sub.handle.is_finished(),
            Some(Slot::Removing(_)) => false,
            None => true,
        }
    }

    /// Leave the URL's running stream as a reservation whose task is gone:
    /// a removal's first turn, then its task ended short of its own lift
    /// and no remover behind it. For the cases of the add that finds such a
    /// reservation.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn strand_reservation(&self, worker_url: &str) {
        let taken = {
            let mut handles = self.worker_handles.lock().await;
            Self::begin_removal(&mut handles, &self.host, worker_url)
        };
        if let Some(sub) = taken {
            sub.handle.abort();
            let _ = sub.handle.await;
        }
    }

    /// [`Self::slot_ids`] under a lock the caller holds.
    #[cfg(any(test, feature = "test-util"))]
    fn ids_under(handles: &Slots<Slot>, worker_url: &str) -> (Option<u64>, Option<u64>) {
        match handles.get(worker_url) {
            Some(Slot::Active(sub)) => (Some(sub.id), None),
            Some(Slot::Removing(held)) => (None, Some(held.id)),
            None => (None, None),
        }
    }

    /// The key a model's subscriptions are held under: an empty model id
    /// maps to `UNKNOWN_MODEL_ID`.
    fn normalize_model_id(model_id: &str) -> String {
        if model_id.is_empty() {
            UNKNOWN_MODEL_ID.to_string()
        } else {
            model_id.to_string()
        }
    }
}

impl<H: KvEventHost> Drop for KvEventCollector<H> {
    fn drop(&mut self) {
        if let Ok(mut handles) = self.worker_handles.try_lock() {
            for (_, slot) in handles.drain() {
                if let Slot::Active(sub) = slot {
                    let _ = sub.shutdown_tx.send(());
                    sub.handle.abort(); // Can't await in Drop, abort as fallback
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    mod refusal_tests;

    use std::time::Duration;

    use tracing_test::traced_test;

    use super::*;
    use crate::{
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, ResyncReason},
            MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS,
        },
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::{HealthCheckConfig, RuntimeType, WorkerType},
    };

    /// A host that records what the collector asks of it, over a sink that
    /// takes nothing in.
    #[derive(Default)]
    struct RecordingHost {
        calls: parking_lot::Mutex<Vec<String>>,
        /// Whether `open` refuses with `Skip`: the task then ends by itself, at once.
        refuses_open: bool,
        /// Whether `open` falls back to `LoadsOnly`.
        loads_only_open: bool,
        opened: tokio::sync::Notify,
    }

    impl RecordingHost {
        fn calls(&self) -> Vec<String> {
            self.calls.lock().clone()
        }
    }

    impl KvEventHost for RecordingHost {
        type Sink = NullSink;
        type Ticket = ();

        fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) {
            self.calls
                .lock()
                .push(format!("enroll {model} {}", worker.url()));
        }

        fn open(
            &self,
            (): (),
            worker: &Arc<dyn Worker>,
            model: &str,
        ) -> Option<KvEventFeed<NullSink>> {
            self.calls
                .lock()
                .push(format!("open {model} {}", worker.url()));
            let feed = (!self.refuses_open).then(|| (Arc::new(NullSink), ()));
            self.opened.notify_waiters();
            feed
        }

        fn open_stream(
            &self,
            (): (),
            worker: &Arc<dyn Worker>,
            model: &str,
        ) -> KvEventOpen<NullSink> {
            if self.loads_only_open && !self.refuses_open {
                self.calls
                    .lock()
                    .push(format!("open {model} {}", worker.url()));
                self.opened.notify_waiters();
                return KvEventOpen::LoadsOnly;
            }
            match self.open((), worker, model) {
                Some(feed) => KvEventOpen::Feed(feed),
                None => KvEventOpen::Skip,
            }
        }

        fn model_left(&self, model: &str) {
            self.calls.lock().push(format!("model_left {model}"));
        }
    }

    /// A sink that admits nothing and keeps nothing.
    struct NullSink;

    impl KvEventSink for NullSink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }

        fn reconnected(&self, (): ()) {}

        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }

        fn removed(&self, (): ()) {}

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    /// A collector over a recording host.
    fn new_collector() -> KvEventCollector<RecordingHost> {
        KvEventCollector::new(Arc::new(RecordingHost::default()))
    }

    /// An events subscription asks the host in order: `enroll` at the add,
    /// `open` in the task, and `model_left` once the model's last events
    /// subscription is gone. A loads-only one asks it nothing.
    #[tokio::test]
    async fn an_events_subscription_asks_the_host_and_a_loads_only_one_does_not() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let loads = unconnected_grpc_worker_at("grpc://127.0.0.1:4");
        collector
            .on_worker_added(&loads, SubscriptionKind::Loads)
            .await;
        assert!(host.calls().is_empty(), "a loads-only one asks nothing");

        // Both serve one model. The loads-only subscription does not keep
        // the model for the host, and its own removal tells the host
        // nothing more.
        let events = unconnected_grpc_worker_at("grpc://127.0.0.1:5");
        collector
            .on_worker_added(&events, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.on_worker_removed(events.url()).await;
        let asked = [
            "enroll unknown grpc://127.0.0.1:5",
            "open unknown grpc://127.0.0.1:5",
            "model_left unknown",
        ];
        assert_eq!(host.calls(), asked, "the loads-only one keeps no model");
        collector.on_worker_removed(loads.url()).await;
        assert_eq!(host.calls(), asked, "its removal asks nothing");
    }

    async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        for _ in 0..200 {
            if condition() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting until {what}");
    }

    /// The late-write test's worker address, one no other test of this binary
    /// registers. The series store is the process's, and a registration of
    /// the same address by a test on another thread would clear its
    /// retirement under this test's assertions.
    const LATE_WRITE_URL: &str = "grpc://127.0.0.1:2";

    /// A gRPC worker at [`LATE_WRITE_URL`].
    fn unconnected_grpc_worker() -> Arc<dyn Worker> {
        unconnected_grpc_worker_at(LATE_WRITE_URL)
    }

    /// The replacement test's address: its registry
    /// registrations publish the address's series, which the late-write
    /// test's retirement assertions on [`LATE_WRITE_URL`] must not see.
    const REPLACED_URL: &str = "grpc://127.0.0.1:3";

    /// A gRPC worker at `url` that never connects: it has no engine handle,
    /// so every round of its task backs off, and the task lives until its
    /// shutdown with no engine involved.
    fn unconnected_grpc_worker_at(url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    /// The subscription task writes for its worker after the loop has
    /// returned it (the gauge `lift_turn` lowers), and it keeps a
    /// handle on the worker through that write: the series store forgets a
    /// removed address once no handle on its workers is left, so a late write
    /// by name alone would recreate the address's series for good.
    #[test]
    fn a_removals_late_write_recreates_no_series_for_the_address() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

        let series = worker_series::installed_or_default();
        let recorder = WorkerSeriesRecorder::new(
            PrometheusBuilder::new().build_recorder(),
            Arc::clone(series),
        );
        let listed = || {
            let mut rendered = String::new();
            series.render_into(&mut rendered);
            rendered
                .lines()
                .any(|line| line.contains(&format!("worker=\"{LATE_WRITE_URL}\"")))
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        // The spawned task runs on this thread, under the local recorder.
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let collector = new_collector();
                let worker = unconnected_grpc_worker();
                let url = worker.url().to_string();
                let witness = Arc::downgrade(&worker);
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
                // The task starts at this thread's first yield. From then on it
                // holds the worker twice, in its loop and in the handle it keeps
                // for the removal writes: three strong counts with this test's.
                wait_until("the task holds the worker", || witness.strong_count() >= 3).await;
                assert!(listed(), "the subscription publishes the worker's series");

                // The registry's removal retires the address with the worker's
                // witness; from here the task alone holds the worker.
                Metrics::remove_worker_metrics(&url, Arc::downgrade(&worker));
                drop(worker);
                // The removal up to its shutdown signal, as `on_worker_removed`
                // does it, under a slot lock this test keeps: the task's
                // cleanup waits at that lock once its loop has returned.
                let mut handles = collector.worker_handles.lock().await;
                let Some(Slot::Active(sub)) = handles.remove(&url) else {
                    panic!("an active subscription");
                };
                let mut done = sub.done.clone();
                handles.insert(
                    url.clone(),
                    Slot::Removing(Reservation {
                        id: sub.id,
                        done: sub.done.clone(),
                        model_id: sub.model_id.clone(),
                        kind: sub.kind,
                        runtime: sub.runtime.clone(),
                    }),
                );
                let _ = sub.shutdown_tx.send(());
                wait_until("the loop has returned its worker", || {
                    witness.strong_count() <= 1
                })
                .await;
                assert_eq!(
                    witness.strong_count(),
                    1,
                    "the task holds the worker through its removal writes"
                );
                series.run_upkeep();
                assert!(
                    series.is_retired(&url),
                    "the address stays retired while the task can still write"
                );

                drop(handles);
                let _ = done.changed().await;
                assert_eq!(
                    witness.strong_count(),
                    0,
                    "the task is gone with its handle"
                );
                series.run_upkeep();
                assert!(
                    !series.is_retired(&url),
                    "the address is forgotten once the task is gone"
                );
                assert!(!listed(), "the removal's late write recreated no series");
            });
        });
    }

    /// A re-registration replaces the worker object under its URL (an
    /// upsert of a changed spec, a replacement by id, a label refresh) and
    /// the host adds it again. The stream started for the old object
    /// must not stay: its records would reach an object the registry no
    /// longer holds, whose pushed loads the load snapshot fences out and
    /// whose receipts suppress the URL's poll. The add with the new object
    /// restarts the stream for it; a second add of the same object changes
    /// nothing.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_re_registration_under_the_url_restarts_the_stream_for_the_new_object() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        let second = unconnected_grpc_worker();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        assert!(
            !logs_contain("Restarting KV event subscription"),
            "the same object's second add keeps its stream"
        );

        let old = Arc::downgrade(&first);
        drop(first);
        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));
        assert!(
            old.upgrade().is_none(),
            "the old stream's task has ended and released the old object"
        );
        logs_assert(|lines: &[&str]| {
            match lines
                .iter()
                .filter(|line| line.contains("Starting KV event subscription"))
                .count()
            {
                2 => Ok(()),
                n => Err(format!("{n} starts for two objects under one URL")),
            }
        });
        collector.stop().await;
    }

    /// A replacement that streams nothing (its host wants neither its events
    /// nor its loads) ends the stream the object it replaced had under the
    /// URL: the records on that stream would keep reaching an object the
    /// registry no longer holds, and nothing else on the replace path stops
    /// it.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_replacement_that_streams_nothing_ends_the_stream_of_the_object_it_replaced() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        let url = first.url().to_string();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let old = Arc::downgrade(&first);
        drop(first);

        let second = unconnected_grpc_worker();
        collector.on_worker_added_without_stream(&second).await;
        assert!(logs_contain(
            "Ending the KV event subscription of a replaced worker"
        ));
        assert!(
            old.upgrade().is_none(),
            "the old stream's task has ended and released the old object"
        );
        assert_eq!(
            collector.slot_ids(&url).await,
            (None, None),
            "the URL's slot is empty: nothing streams and nothing is reserved"
        );
        logs_assert(|lines: &[&str]| {
            match lines
                .iter()
                .filter(|line| line.contains("Starting KV event subscription"))
                .count()
            {
                1 => Ok(()),
                n => Err(format!("{n} starts: the replacement streams nothing")),
            }
        });
        collector.stop().await;
    }

    /// The registry replaced the worker again before its call ran, and the
    /// add for the object it holds now has restarted the stream: the call
    /// for the object nobody holds leaves that stream alone. A removal by
    /// URL here would take it.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_replacement_that_streams_nothing_leaves_the_stream_the_registry_holds() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        drop(first);

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        collector
            .on_worker_added(&third, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let held = active.expect("the add of the third restarted the stream");
        assert_eq!(removing, None);

        collector.on_worker_added_without_stream(&second).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(held), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "no KV event stream to end for a worker the registry no longer holds"
        ));
        collector.stop().await;
    }

    /// A worker that streams nothing now, with the stream its add under a
    /// kind started: that stream stays. The collector never ends or restarts a
    /// stream for the object it was started for; an add with another kind
    /// leaves it too.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_that_streams_nothing_keeps_the_stream_started_for_it() {
        let collector = Arc::new(new_collector());
        let worker = unconnected_grpc_worker();
        let url = worker.url().to_string();
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(&url).await;
        let started = active.expect("the add started a stream");
        assert_eq!(removing, None);

        collector.on_worker_added_without_stream(&worker).await;
        assert_eq!(
            collector.slot_ids(&url).await,
            (Some(started), None),
            "the stream started for the object stays"
        );
        assert!(!logs_contain("Ending the KV event subscription"));
        collector.stop().await;
    }

    /// The removal step runs after the registry let the worker go, and a
    /// registration under the same URL in between may hold a new object
    /// whose add restarted the stream for it. The removal of the old object
    /// leaves that stream: a removal by URL alone would take it and leave
    /// the new object registered with no stream until its next add.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_leaves_the_stream_of_the_object_the_registry_holds() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;

        // The removal took the first out; a registration put the second in
        // and its add restarted the stream before the removal's call here.
        assert!(
            registry.remove(&id).is_some(),
            "the first leaves the registry"
        );
        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let held = active.expect("the add of the second restarted the stream");
        assert_eq!(removing, None);

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(held), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "KV event stream left to the worker the registry holds under the URL"
        ));
        collector.stop().await;
    }

    /// The registry holds a new object whose add has not run yet: the
    /// stream under the URL is still the removed object's, and the removal
    /// ends it. The new object's add then starts afresh.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_ends_an_old_stream_under_an_object_not_yet_added() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        assert!(
            registry.remove(&id).is_some(),
            "the first leaves the registry"
        );
        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the first's stream ended and its reservation was lifted"
        );
        assert!(logs_contain("Stopping KV event subscription"));
        collector.stop().await;
    }

    /// With nobody under the URL the removal ends the stream: the registry
    /// is read, not assumed, and an unheld address keeps no stream.
    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_with_nobody_under_the_url_ends_the_stream() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let worker = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&worker))
            .expect("the registration under the address");
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        assert!(
            registry.remove(&id).is_some(),
            "the worker leaves the registry"
        );

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the stream ended and its reservation was lifted"
        );
        assert!(!logs_contain("left to the worker the registry holds"));
        collector.stop().await;
    }

    /// The restart takes the stream it found under the URL on the lock turn
    /// that found it. Made on a later turn, by URL, the removal would take
    /// whatever stream sat there by then, and between the two turns another
    /// add can run. The test holds the lock when the restart is first polled
    /// and queues a read of the slot behind the restart's turn: the lock is
    /// fair, so the read runs the moment that turn ends, before any later
    /// turn, and finds the reservation. The rest is the race run to its end:
    /// a third object replaces the second and starts its stream while the
    /// restart waits for the old task, and the resumed restart leaves that
    /// stream to it.
    #[traced_test]
    #[tokio::test]
    async fn a_restart_reserves_the_slot_on_its_own_lock_turn() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let stopped = active.expect("the first add started a stream");
        assert_eq!(removing, None);
        drop(first);

        // The second replaces the first in place. Polled against a held
        // lock, its restart queues for its first turn, and a read of the
        // slot queues right behind it.
        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut restart =
            std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
        let mut read = std::pin::pin!(collector.worker_handles.lock());
        let held = collector.worker_handles.lock().await;
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart queues for the held lock"
        );
        assert!(
            std::future::Future::poll(read.as_mut(), &mut cx).is_pending(),
            "the read queues behind the restart"
        );
        drop(held);
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart's first turn ends in its wait for the old task"
        );
        {
            let handles = read.await;
            assert_eq!(
                KvEventCollector::<RecordingHost>::ids_under(&handles, url),
                (None, Some(stopped)),
                "the turn that found the stream left its reservation"
            );
        }
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));

        // A third object replaces the second while the restart waits, and
        // its add runs to its end: the old task ends on the stop it was
        // sent, and the third's stream starts.
        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        tokio::time::timeout(
            Duration::from_secs(30),
            collector.on_worker_added(&third, SubscriptionKind::Loads),
        )
        .await
        .expect("the third add ends once the old task has");
        let (active, removing) = collector.slot_ids(url).await;
        let started = active.expect("the third add started a stream");
        assert_ne!(started, stopped);
        assert_eq!(removing, None);

        // The restart resumes behind a task that has ended, for an object
        // the registry no longer holds: the third's stream is not its to
        // take.
        tokio::time::timeout(Duration::from_secs(30), restart)
            .await
            .expect("the restart ends behind the ended task");
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(started), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "no KV event stream for a worker the registry no longer holds"
        ));
        tokio::time::timeout(Duration::from_secs(30), collector.stop())
            .await
            .expect("the stop ends the stream left");
    }

    /// A task that ended by itself leaves its slot active (a host that
    /// refuses the open, an engine that serves no events). The removal that
    /// finds it frees the slot on that same turn of the lock and tells the
    /// host, so a caller that goes away right after that turn leaves no
    /// reservation behind. The removal queues for a held lock with a read of
    /// the slot right behind it: the lock is fair, so the read runs the
    /// moment the removal's first turn ends.
    #[tokio::test]
    async fn a_removal_behind_an_ended_task_frees_the_slot_on_its_own_lock_turn() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:6");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let mut ended = false;
        for _ in 0..200 {
            ended = collector.task_ended(url).await;
            if ended {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ended, "the task ends behind the refused open");
        let (active, removing) = collector.slot_ids(url).await;
        assert!(
            active.is_some(),
            "a task that ended by itself keeps its slot"
        );
        assert_eq!(removing, None);

        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            let mut removal = std::pin::pin!(collector.on_worker_removed(url));
            let mut read = std::pin::pin!(collector.worker_handles.lock());
            let held = collector.worker_handles.lock().await;
            assert!(
                std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
                "the removal queues for the held lock"
            );
            assert!(
                std::future::Future::poll(read.as_mut(), &mut cx).is_pending(),
                "the read queues behind the removal"
            );
            drop(held);
            assert!(
                std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
                "the removal's first turn ends in its wait for the lock the read has"
            );
            let handles = read.await;
            assert_eq!(
                KvEventCollector::<RecordingHost>::ids_under(&handles, url),
                (None, None),
                "the turn that found the ended task freed the slot"
            );
            // The removal is dropped here in its wait, as a timeout drops it.
        }
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:6",
                "open unknown grpc://127.0.0.1:6",
                "model_left unknown",
            ]
        );
        assert_eq!(collector.slot_ids(url).await, (None, None));

        // Nothing is left to wait for: the address's next add starts afresh.
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(active.is_some(), "the next add starts a stream at once");
        assert_eq!(removing, None);
        collector.stop().await;
    }

    /// The add that restarts a stream waits for the old task to end. A
    /// caller's timeout that drops it in that wait (a host may run the add
    /// under one) leaves the removal to the old task's own exit path and the
    /// URL without a stream; the next add of the new object starts one
    /// afresh, with no second restart.
    #[traced_test]
    #[tokio::test]
    async fn an_add_dropped_while_it_waits_for_the_old_task_leaves_the_next_add_a_fresh_start() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let old = Arc::downgrade(&first);
        drop(first);

        let second = unconnected_grpc_worker();
        {
            // One poll: the slot is found streaming for another object, the
            // old task is told to stop, and the add waits for its end. Then
            // the add is dropped, as a timeout around it drops it.
            let mut add =
                std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(add.as_mut(), &mut cx).is_pending(),
                "the restart waits for the old task to end"
            );
        }
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));
        wait_until(
            "the old task ends on its own and releases its object",
            || old.upgrade().is_none(),
        )
        .await;

        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        logs_assert(|lines: &[&str]| {
            let count = |needle: &str| lines.iter().filter(|line| line.contains(needle)).count();
            match (
                count("Restarting KV event subscription"),
                count("Starting KV event subscription"),
            ) {
                (1, 2) => Ok(()),
                other => Err(format!(
                    "{other:?} restarts and starts; one restart and two starts expected"
                )),
            }
        });
        collector.stop().await;
    }

    /// A worker removed and added again under its URL while the old task
    /// still waits to tell the sink that the worker left: the add waits for
    /// that task's end, so the host hears that the model left before the new
    /// subscription enrolls. The removal permits are the process's: held
    /// here, they hold the old task at its last word to the sink.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_same_url_re_add_waits_for_the_old_tasks_end() {
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:10");
        let url = worker.url().to_string();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;

        let permits = SINK_REMOVAL_PERMITS
            .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
            .await
            .expect("the removal semaphore is open");
        #[expect(
            clippy::disallowed_methods,
            reason = "the removal and the re-add are awaited below"
        )]
        let removal = tokio::spawn({
            let collector = Arc::clone(&collector);
            let url = url.clone();
            async move { collector.on_worker_removed(&url).await }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!removal.is_finished(), "the removal waits for the old task");
        #[expect(
            clippy::disallowed_methods,
            reason = "the removal and the re-add are awaited below"
        )]
        let re_add = tokio::spawn({
            let collector = Arc::clone(&collector);
            let worker = Arc::clone(&worker);
            async move {
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
            }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!re_add.is_finished(), "the re-add waits for the old task");
        assert_eq!(host.calls().len(), 2, "the host hears nothing meanwhile");

        drop(permits);
        removal.await.expect("removal task");
        re_add.await.expect("re-add task");
        assert_eq!(
            host.calls()[..4],
            [
                "enroll unknown grpc://127.0.0.1:10",
                "open unknown grpc://127.0.0.1:10",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:10",
            ]
        );
        collector.stop().await;
    }

    /// A caller may drop the removal before the old task has ended (a
    /// registry's removal step runs under a timeout). The reservation it
    /// left does not outlive the task: the task lifts it at its own end,
    /// with nobody awaiting the removal, and the host hears that the model
    /// left.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_removal_leaves_its_reservation_to_the_task() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:11");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        let (reserved, _) = collector.slot_ids(url).await;

        let permits = SINK_REMOVAL_PERMITS
            .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
            .await
            .expect("the removal semaphore is open");
        let removal =
            tokio::time::timeout(Duration::from_millis(200), collector.on_worker_removed(url))
                .await;
        assert!(
            removal.is_err(),
            "the removal was still waiting for the old task"
        );
        assert_eq!(
            collector.slot_ids(url).await,
            (None, reserved),
            "the reservation stands while the old task has not ended"
        );
        assert_eq!(host.calls().len(), 2, "the host hears nothing meanwhile");

        drop(permits);
        wait_until("the old task lifts its reservation", || {
            host.calls().len() == 3
        })
        .await;
        assert_eq!(host.calls()[2], "model_left unknown");
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// An add can find a reservation whose task is gone and that nobody
    /// lifted. It lifts it as the task would have, before it starts the
    /// worker's stream: the host hears that the model's last events
    /// subscription left, ahead of the new one's `enroll`.
    #[tokio::test]
    async fn an_add_behind_a_dead_reservation_tells_the_host_the_model_left() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:7");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        let (stranded, _) = collector.slot_ids(url).await;
        collector.strand_reservation(url).await;
        assert_eq!(collector.slot_ids(url).await, (None, stranded));

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(
            active.is_some_and(|id| Some(id) != stranded),
            "the add starts a stream of its own"
        );
        assert_eq!(removing, None, "the add lifted the dead reservation");
        assert_eq!(
            host.calls()[..4],
            [
                "enroll unknown grpc://127.0.0.1:7",
                "open unknown grpc://127.0.0.1:7",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:7",
            ]
        );
        collector.stop().await;
    }

    /// The same add while another worker of the model still streams its
    /// events: the model has not left, and the host hears nothing of it.
    #[tokio::test]
    async fn an_add_behind_a_dead_reservation_keeps_a_model_another_worker_feeds() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let stays = unconnected_grpc_worker_at("grpc://127.0.0.1:8");
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:9");
        let url = worker.url();
        collector
            .on_worker_added(&stays, SubscriptionKind::Events)
            .await;
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("both tasks open their places", || host.calls().len() == 4).await;
        collector.strand_reservation(url).await;

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(active.is_some(), "the add starts a stream of its own");
        assert_eq!(removing, None, "the add lifted the dead reservation");
        let calls = host.calls();
        assert!(
            !calls.iter().any(|call| call.starts_with("model_left")),
            "another worker still feeds the model: {calls:?}"
        );
        collector.stop().await;
    }

    /// A task that ends by itself makes its own lift turn: it finds its
    /// slot still active and marks it ended there, under the slot lock.
    #[tokio::test]
    async fn a_task_that_ends_by_itself_marks_its_slot_ended() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:15");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let mut marked = false;
        for _ in 0..200 {
            marked = matches!(
                collector.worker_handles.lock().await.get(url),
                Some(Slot::Active(sub)) if sub.ended
            );
            if marked {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            marked,
            "the task marks its active slot on its own lift turn"
        );
        collector.on_worker_removed(url).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// Between its own lift turn and its end a task has marked its slot
    /// ended while its channel is still open. The removal that begins then
    /// frees the slot on its first turn and tells the host: no reservation
    /// is left behind a task that lifts nothing more. The slot is laid here
    /// as such a task leaves it, since the two steps of a real task are a
    /// few instructions apart.
    #[tokio::test]
    async fn a_removal_behind_a_task_past_its_lift_frees_the_slot_on_its_first_turn() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:16");
        let url = worker.url();
        let (shutdown_tx, _shutdown_rx) = oneshot::channel();
        // The sender is held to the case's end: the channel stays open.
        let (_done_tx, done) = watch::channel(());
        #[expect(
            clippy::disallowed_methods,
            reason = "the case's stand-in for a subscription's task ends at once"
        )]
        let handle = tokio::spawn(async {});
        let mut handles = collector.worker_handles.lock().await;
        handles.join(url, &worker, "m".to_string(), SubscriptionKind::Events);
        handles.insert(
            url.to_string(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Events,
                runtime: None,
                shutdown_tx,
                done,
                ended: true,
            }),
        );
        let taken = KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &host, url);
        assert!(taken.is_some(), "the removal takes the subscription out");
        assert!(
            handles.get(url).is_none(),
            "no reservation is left behind a task past its lift"
        );
        assert!(
            !handles.holds(url, &worker),
            "the member left with its stream"
        );
        assert_eq!(host.calls(), ["model_left m"]);
    }

    /// A task that never reaches its own lift turn (an abort, a panic past
    /// its guard) leaves its reservation to the remover: the removal lifts
    /// it after its wait, frees the slot and tells the host.
    #[tokio::test]
    async fn a_removal_behind_a_task_short_of_its_lift_lifts_after_its_wait() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:20");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;

        // The removal's first turn finds the task alive and leaves its
        // reservation; then the task is gone short of its lift turn.
        let sub = {
            let mut handles = collector.worker_handles.lock().await;
            KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &host, url)
        }
        .expect("the removal takes the subscription out");
        assert_eq!(collector.slot_ids(url).await, (None, Some(sub.id)));
        sub.handle.abort();
        collector.finish_removal(url, sub).await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(
            host.calls().last().map(String::as_str),
            Some("model_left unknown"),
            "the remover's lift tells the host"
        );
    }

    /// The host hears that a model left once, when the model's last slot is
    /// freed: a reservation counts until it is lifted, since its task may
    /// still feed the sink. Two reservations of one model are laid here as
    /// two removals' first turns leave them.
    #[tokio::test]
    async fn a_model_leaves_with_its_last_reservation() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let urls = ["grpc://127.0.0.1:21", "grpc://127.0.0.1:22"];
        // The senders are held to the case's end: both tasks still run.
        let (_first_tx, first_done) = watch::channel(());
        let (_second_tx, second_done) = watch::channel(());
        let mut handles = collector.worker_handles.lock().await;
        let mut ids = Vec::new();
        for (url, done) in urls.into_iter().zip([first_done, second_done]) {
            let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            ids.push(id);
            handles.insert(
                url.to_string(),
                Slot::Removing(Reservation {
                    id,
                    done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Events,
                    runtime: None,
                }),
            );
        }

        KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &host, urls[0], ids[0]);
        assert!(
            host.calls().is_empty(),
            "the model keeps a subscription that is still leaving"
        );
        KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &host, urls[1], ids[1]);
        assert_eq!(host.calls(), ["model_left m"]);
    }

    /// A task's lift turn marks its own slot alone: one that makes it after
    /// a later subscription stands under its address leaves that slot as it
    /// is. Marked by the old task, the later subscription's removal would
    /// free the slot at once while its task still runs.
    #[tokio::test]
    async fn a_lift_turn_behind_a_later_subscription_marks_nothing() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:23");
        let url = worker.url();
        // The id of an older subscription of the address, whose slot is gone.
        let old = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let (later, _) = collector.slot_ids(url).await;
        assert!(later.is_some(), "the later subscription is active");

        KvEventCollector::<RecordingHost>::lift_turn(
            &collector.worker_handles,
            &host,
            &worker,
            old,
        )
        .await;

        assert!(
            matches!(
                collector.worker_handles.lock().await.get(url),
                Some(Slot::Active(sub)) if !sub.ended
            ),
            "the old task leaves the later subscription unmarked"
        );
        assert_eq!(collector.slot_ids(url).await, (later, None));
        collector.on_worker_removed(url).await;
    }

    /// An add files its worker as the slot's member, and the member leaves on
    /// the removal's first turn, with its stream: the reservation that turn
    /// leaves stands alone, so a later object under the URL is not held.
    #[tokio::test]
    async fn a_slot_holds_its_worker_from_the_add_to_the_removals_first_turn() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:32");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let mut handles = collector.worker_handles.lock().await;
        assert!(handles.holds(url, &worker), "the add files its worker");
        assert!(
            !handles.holds(url, &unconnected_grpc_worker_at(url)),
            "another object under the URL is not the member"
        );

        let sub = KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &host, url)
            .expect("the removal takes the subscription out");
        assert!(
            !handles.holds(url, &worker),
            "the member left with its stream"
        );
        assert!(
            matches!(handles.get(url), Some(Slot::Removing(held)) if held.id == sub.id),
            "the reservation stands alone"
        );
        drop(handles);
        collector.finish_removal(url, sub).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// The one place that starts a slot's task reads the slot's member for
    /// what to stream, and takes nothing of the collector but what a task
    /// holds: the slots, the host, the load sink and the channel of freed
    /// places. A slot with no member, or with one whose object is gone,
    /// starts nothing.
    #[tokio::test]
    async fn a_slots_task_starts_from_its_member_alone() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:33");
        let url = worker.url();
        let start = |handles: &mut Slots<Slot>| {
            KvEventCollector::<RecordingHost>::spawn_slot_task(
                handles,
                &collector.worker_handles,
                &host,
                None,
                &collector.freed_places,
                url,
            );
        };
        {
            let mut handles = collector.worker_handles.lock().await;
            start(&mut handles);
            assert!(handles.get(url).is_none(), "no member, no task");

            let gone = unconnected_grpc_worker_at(url);
            handles.join(url, &gone, "m".to_string(), SubscriptionKind::Events);
            drop(gone);
            start(&mut handles);
            assert!(handles.get(url).is_none(), "no object, no task");
            assert!(host.calls().is_empty(), "the host hears of no stream");

            handles.join(url, &worker, "m".to_string(), SubscriptionKind::Events);
            start(&mut handles);
            assert!(
                matches!(
                    handles.get(url),
                    Some(Slot::Active(sub)) if sub.model_id == "m" && sub.kind == SubscriptionKind::Events
                ),
                "the member's stream is in the slot"
            );
        }
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.on_worker_removed(url).await;
        assert_eq!(
            host.calls(),
            [
                "enroll m grpc://127.0.0.1:33",
                "open m grpc://127.0.0.1:33",
                "model_left m",
            ],
            "the task lives and ends as one an add started"
        );
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// Each rank worker of a data-parallel engine has a slot and a stream of
    /// its own, whatever the stream is for: an engine of four ranks gets four
    /// subscribe calls.
    #[tokio::test(start_paused = true)]
    async fn a_data_parallel_engine_gets_a_stream_for_each_rank_worker() {
        use crate::test_support::{Script, ScriptedEngine};

        for (kind, address) in [
            (SubscriptionKind::Loads, "grpc://127.0.0.1:34"),
            (SubscriptionKind::Events, "grpc://127.0.0.1:35"),
        ] {
            let engine = ScriptedEngine::new(Script::Open);
            let collector = new_collector();
            let ranks: Vec<_> = (0..4)
                .map(|rank| engine.rank_worker(address, rank, 4))
                .collect();
            for worker in &ranks {
                collector.on_worker_added(worker, kind).await;
            }
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(4))
                .await
                .expect("every rank's task subscribes");
            // The streams stay open: no task subscribes a second time. The wait
            // is past any reconnect delay, and costs no time on a paused clock.
            tokio::time::sleep(Duration::from_secs(10)).await;
            assert_eq!(
                engine.calls().len(),
                4,
                "{kind:?}: one stream for each rank worker"
            );
            for worker in &ranks {
                let (active, removing) = collector.slot_ids(worker.url()).await;
                assert!(
                    active.is_some(),
                    "{kind:?}: each rank has a slot of its own"
                );
                assert_eq!(removing, None);
                assert!(
                    !collector.task_ended(worker.url()).await,
                    "{kind:?}: each rank's task still runs"
                );
            }
            collector.stop().await;
        }
    }

    /// A stop ends the tasks and tells the host of no model: what the host
    /// keeps for a model is the host's to clear.
    #[tokio::test]
    async fn a_stop_tells_the_host_of_no_model() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:12");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.stop().await;
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:12",
                "open unknown grpc://127.0.0.1:12",
            ],
            "a stop asks the host nothing"
        );
    }

    /// A stop is for good: an add that comes after it starts no task, takes
    /// no slot and asks the host nothing.
    #[tokio::test]
    async fn an_add_after_a_stop_starts_nothing() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.stop().await;
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:17");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert!(
            host.calls().is_empty(),
            "a stopped collector asks the host nothing"
        );
    }

    /// The add reads the stop on each of its turns: one that waited for an
    /// old task to end while the stop came starts nothing on its next turn,
    /// where it would have started a task the stop never ends.
    #[tokio::test]
    async fn an_add_that_waited_through_a_stop_starts_nothing() {
        let collector = new_collector();
        let url = "grpc://127.0.0.1:18";
        let first = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let (old, _) = collector.slot_ids(url).await;
        assert!(old.is_some(), "the first object's stream is active");

        // Another object under the address: its add takes the old stream
        // out and waits for the old task to end.
        let second = unconnected_grpc_worker_at(url);
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut restart =
            std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart's first turn ends in its wait for the old task"
        );
        assert_eq!(collector.slot_ids(url).await, (None, old));

        collector.stop().await;
        restart.await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the add starts nothing behind the stop"
        );
    }

    /// A stop returns once no task of the collector runs: it waits for the
    /// task of a removal under way too, which lifts its own reservation. The
    /// reservation is laid here as a removal's first turn leaves it, and the
    /// case holds the channel's end that such a task holds.
    #[tokio::test]
    async fn a_stop_waits_for_the_task_of_a_removal_under_way() {
        let collector = new_collector();
        let (done_tx, done) = watch::channel(());
        collector.worker_handles.lock().await.insert(
            "grpc://127.0.0.1:19".to_string(),
            Slot::Removing(Reservation {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                done,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
            }),
        );

        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut stop = std::pin::pin!(collector.stop());
        assert!(
            std::future::Future::poll(stop.as_mut(), &mut cx).is_pending(),
            "the stop waits for the task of the removal under way"
        );
        // The task ends: its channel closes.
        drop(done_tx);
        stop.await;
    }

    /// A dropped collector aborts its tasks, and an aborted task tells the
    /// host of no model either.
    #[tokio::test]
    async fn a_dropped_collector_tells_the_host_of_no_model() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:13");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        drop(collector);
        wait_until("the aborted task lets go of the host", || {
            Arc::strong_count(&host) == 1
        })
        .await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:13",
                "open unknown grpc://127.0.0.1:13",
            ],
            "a drop asks the host nothing"
        );
    }

    /// An open the host skips is final for the worker object: the slot stays
    /// taken and a second add of the same object asks the host nothing. A new
    /// object under the URL is a new registration: the model leaves with
    /// the old subscription, then the new one enrolls and asks to open.
    #[tokio::test]
    async fn a_skipped_open_is_final_for_the_worker_object() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:14";
        let refused = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&refused, SubscriptionKind::Events)
            .await;
        wait_until("the host skips the open", || host.calls().len() == 2).await;
        collector
            .on_worker_added(&refused, SubscriptionKind::Events)
            .await;
        assert_eq!(
            host.calls().len(),
            2,
            "the same object is not offered again"
        );

        let next = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&next, SubscriptionKind::Events)
            .await;
        wait_until("the new object asks to open", || host.calls().len() == 5).await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:14",
                "open unknown grpc://127.0.0.1:14",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:14",
                "open unknown grpc://127.0.0.1:14",
            ]
        );
    }

    #[tokio::test]
    async fn stopping_an_empty_collector_is_a_no_op() {
        let collector = new_collector();
        collector.stop().await;
    }

    #[tokio::test]
    async fn removing_an_unknown_worker_is_a_no_op() {
        let collector = new_collector();
        collector.on_worker_removed("http://nonexistent:8000").await;
    }

    /// Replacing a gRPC worker whose subscription set `unavailable` with an HTTP worker at the
    /// same URL shares `WorkerRuntime`; retiring the old slot clears both subscription flags
    /// whether the old task already exited or is stopped during replacement.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_non_streaming_http_replacement_clears_runtime_kv_subscription_flags() {
        for (url, refuses_open) in [
            ("grpc://127.0.0.1:24", true),
            ("grpc://127.0.0.1:25", false),
        ] {
            let host = Arc::new(RecordingHost {
                refuses_open,
                ..RecordingHost::default()
            });
            let collector = Arc::new(KvEventCollector::new(host));
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let grpc = unconnected_grpc_worker_at(url);
            registry
                .register(Arc::clone(&grpc))
                .expect("first registration");
            collector
                .on_worker_added(&grpc, SubscriptionKind::Events)
                .await;
            if refuses_open {
                for _ in 0..200 {
                    if collector.task_ended(url).await {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert!(collector.task_ended(url).await, "task should have ended");
            }
            let grpc_rt = grpc.runtime_state().expect("runtime");
            grpc_rt.set_kv_events_unavailable(true);

            let http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&http));
            let http_rt = http.runtime_state().expect("runtime");
            assert!(
                Arc::ptr_eq(&grpc_rt, &http_rt),
                "same-URL replacement shares WorkerRuntime"
            );

            collector.on_worker_added_without_stream(&http).await;
            let totals = http_rt.kv_event_totals().expect("stats initialized");
            assert!(
                !totals.events_subscribed,
                "refuses_open={refuses_open}: non-streaming replacement must clear events_subscribed"
            );
            assert!(
                !totals.unavailable,
                "refuses_open={refuses_open}: non-streaming replacement must clear unavailable"
            );
            collector.stop().await;
        }
    }

    /// `KvEventOpen::LoadsOnly` falls back to a loads-only stream and delivers pushed
    /// load records, whereas `KvEventOpen::Skip` opens no stream at all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn open_loads_only_streams_pushed_loads_and_skip_starts_no_stream() {
        use std::time::Instant;

        use tokio::sync::mpsc;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        let load_batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 9,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let loads_engine = Arc::new(ScriptedEngine::new(Script::StreamOpen(vec![Ok(
            load_batch,
        )])));
        let loads_worker = loads_engine.worker("grpc://127.0.0.1:26");
        let (tx, mut rx) = mpsc::unbounded_channel();
        let sink = Arc::new(HeardLoads(tx));

        let host = Arc::new(RecordingHost {
            loads_only_open: true,
            ..RecordingHost::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);
        collector
            .on_worker_added(&loads_worker, SubscriptionKind::Events)
            .await;

        let running = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("LoadsOnly starts a loads-only stream")
            .expect("channel stays open");
        assert_eq!(running, 9);
        let calls: Vec<bool> = loads_engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(calls, [true], "only a loads_only stream is requested");
        collector.on_worker_removed(loads_worker.url()).await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:26",
                "open unknown grpc://127.0.0.1:26",
                "model_left unknown",
            ]
        );

        let skip_engine = Arc::new(ScriptedEngine::new(Script::Open));
        let skip_worker = skip_engine.worker("grpc://127.0.0.1:27");
        let skip_host = Arc::new(RecordingHost {
            refuses_open: true,
            ..RecordingHost::default()
        });
        let skip_collector = KvEventCollector::new(Arc::clone(&skip_host));
        skip_collector.set_load_sink(&sink);
        let opened = skip_host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        skip_collector
            .on_worker_added(&skip_worker, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(2), opened)
            .await
            .expect("Skip host open called");
        skip_collector.on_worker_removed(skip_worker.url()).await;
        assert!(
            skip_engine.calls().is_empty(),
            "Skip must not start any gRPC stream"
        );
    }

    /// A failed relay falls back to `loads_only`, then reopens a fresh event feed and
    /// clears `unavailable` once the loads stream disconnects for a restarted servicer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_relay_reopens_events_and_clears_unavailable_after_loads_stream_reconnects() {
        use std::{
            sync::atomic::{AtomicUsize, Ordering},
            time::Instant,
        };

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::{kv_cache_event, EngineLoad, KvBlock, KvBlocksStored, KvCacheEvent},
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        struct RecordingSink {
            admitted: mpsc::UnboundedSender<(usize, u64)>,
            removed: mpsc::UnboundedSender<usize>,
        }

        impl KvEventSink for RecordingSink {
            type Batch = KvEventBatch;
            type Id = usize;

            fn admit(
                &self,
                id: usize,
                _rank: u16,
                facts: BatchFacts,
                _batch: &KvEventBatch,
            ) -> BatchOutcome {
                let _ = self.admitted.send((id, facts.sequence));
                BatchOutcome::Applied
            }

            fn reconnected(&self, _id: usize) {}
            fn resync(&self, _id: usize, _rank: Option<u16>, _reason: ResyncReason) {}
            fn cursor(&self, _id: usize, _rank: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, id: usize) {
                let _ = self.removed.send(id);
            }
            fn block_size(&self, _model: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _model: &str, _size: u32) {}
        }

        struct ReopeningHost {
            next_id: AtomicUsize,
            sink: Arc<RecordingSink>,
        }

        impl KvEventHost for ReopeningHost {
            type Sink = RecordingSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<RecordingSink>> {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                Some((Arc::clone(&self.sink), id))
            }
        }

        let load_batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 11,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let event_batch = KvEventBatch {
            sequence_number: 1,
            events: vec![KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 1,
                        token_ids: vec![0, 1, 2, 3],
                        block_size: 4,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::failed_precondition(
                "SubscribeKvEvents: the relay for tcp://127.0.0.1:5557 is down",
            )),
            Script::Stream(vec![
                Ok(load_batch),
                Err(Status::unavailable("servicer restarting")),
            ]),
            Script::StreamOpen(vec![Ok(event_batch)]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:28");

        let (load_tx, mut load_rx) = mpsc::unbounded_channel();
        let (admit_tx, mut admit_rx) = mpsc::unbounded_channel();
        let (removed_tx, mut removed_rx) = mpsc::unbounded_channel();
        let host = Arc::new(ReopeningHost {
            next_id: AtomicUsize::new(0),
            sink: Arc::new(RecordingSink {
                admitted: admit_tx,
                removed: removed_tx,
            }),
        });
        let collector = KvEventCollector::new(host);
        let load_sink = Arc::new(HeardLoads(load_tx));
        collector.set_load_sink(&load_sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), load_rx.recv())
                .await
                .expect("loads-only fallback delivers load while relay is down")
                .expect("load channel open"),
            11
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("initial failed feed removed from sink")
                .expect("removed channel open"),
            1
        );

        let (feed_id, seq) = tokio::time::timeout(Duration::from_secs(5), admit_rx.recv())
            .await
            .expect("restarted servicer reopens events feed and admits batches")
            .expect("admit channel open");
        assert_eq!(feed_id, 2, "fresh event feed opened after servicer restart");
        assert_eq!(seq, 1);

        let calls: Vec<bool> = engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(
            calls,
            [false, true, false],
            "events failed -> loads_only -> events reopened on reconnect"
        );
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| !totals.unavailable),
            "unavailable flag clears once events reconnect"
        );

        collector.on_worker_removed(worker.url()).await;
    }

    /// `UNIMPLEMENTED` stays permanently on `loads_only` even when the loads stream reconnects.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unimplemented_stays_on_loads_only_across_reconnects() {
        use std::time::Instant;

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        let load = |running| KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: running,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::unimplemented("KV cache events not enabled")),
            Script::Stream(vec![
                Ok(load(17)),
                Err(Status::unavailable("transient disconnect")),
            ]),
            Script::StreamOpen(vec![Ok(load(23))]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:29");
        let (tx, mut rx) = mpsc::unbounded_channel();
        let sink = Arc::new(HeardLoads(tx));

        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), rx.recv())
                .await
                .expect("first loads-only stream delivers load")
                .expect("channel open"),
            17
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("reconnected loads-only stream delivers load")
                .expect("channel open"),
            23
        );
        let calls: Vec<bool> = engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(
            calls,
            [false, true, true],
            "UNIMPLEMENTED stays on loads_only across reconnects without re-probing events"
        );
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| totals.unavailable),
            "UNIMPLEMENTED leaves unavailable raised"
        );
        collector.on_worker_removed(worker.url()).await;
    }

    /// Dropping the collector while a task holds the slot lock to re-enroll still shuts
    /// down the task instead of letting it retain the map and reopen streams forever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_collector_during_re_enroll_stops_the_task_without_reopening() {
        collector_dropped_during_re_enroll(false).await;
    }

    /// The same where the task re-enrolls for a freed place, behind an open the host
    /// answered `LoadsOnly`: it opens no place once the collector is gone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_collector_during_a_retrys_enroll_stops_the_task_without_opening() {
        collector_dropped_during_re_enroll(true).await;
    }

    /// The collector dropped inside the task's second `enroll`: that of a reopen after a
    /// relay failure, or with `refused_first` that of a retry at a freed place.
    async fn collector_dropped_during_re_enroll(refused_first: bool) {
        use std::{
            sync::{
                atomic::{AtomicUsize, Ordering},
                mpsc as std_mpsc,
            },
            time::Instant,
        };

        use tonic::Status;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct IgnoredLoads;

        impl PushedLoadSink for IgnoredLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                _record: &EngineLoad,
                _received_at: Instant,
            ) {
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        struct BlockingReEnrollHost {
            /// Whether the host answers its first open `LoadsOnly`.
            refuses_first: bool,
            enroll_calls: AtomicUsize,
            open_calls: Arc<AtomicUsize>,
            re_enroll_entered: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
            re_enroll_release: parking_lot::Mutex<Option<std_mpsc::Receiver<()>>>,
            _host_dropped: watch::Sender<()>,
        }

        impl KvEventHost for BlockingReEnrollHost {
            type Sink = NullSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {
                if self.enroll_calls.fetch_add(1, Ordering::SeqCst) == 1 {
                    if let Some(entered) = self.re_enroll_entered.lock().take() {
                        let _ = entered.send(());
                    }
                    if let Some(release) = self.re_enroll_release.lock().take() {
                        let _ = release.recv();
                    }
                }
            }

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<NullSink>> {
                self.open_calls.fetch_add(1, Ordering::SeqCst);
                Some((Arc::new(NullSink), ()))
            }

            fn open_stream(
                &self,
                (): (),
                worker: &Arc<dyn Worker>,
                model: &str,
            ) -> KvEventOpen<NullSink> {
                if self.refuses_first && self.open_calls.load(Ordering::SeqCst) == 0 {
                    self.open_calls.fetch_add(1, Ordering::SeqCst);
                    return KvEventOpen::LoadsOnly;
                }
                self.open((), worker, model)
                    .map_or(KvEventOpen::Skip, KvEventOpen::Feed)
            }
        }

        // A relay failure, then a loads stream that breaks: the task reopens. Or one
        // loads stream that stays open, beside which a refused task waits for a place.
        let (script, url, subscribe_calls) = if refused_first {
            (Script::Open, "grpc://127.0.0.1:64", 1)
        } else {
            let relay_down = Script::Sequence(vec![
                Script::Refuse(Status::failed_precondition("relay down")),
                Script::Stream(vec![Err(Status::unavailable("servicer restarting"))]),
                Script::StreamOpen(Vec::new()),
            ]);
            (relay_down, "grpc://127.0.0.1:30", 2)
        };
        let engine = Arc::new(ScriptedEngine::new(script));
        let worker = engine.worker(url);

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let (dropped_tx, mut dropped_rx) = watch::channel(());
        let open_calls = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(BlockingReEnrollHost {
            refuses_first: refused_first,
            enroll_calls: AtomicUsize::new(0),
            open_calls: Arc::clone(&open_calls),
            re_enroll_entered: parking_lot::Mutex::new(Some(entered_tx)),
            re_enroll_release: parking_lot::Mutex::new(Some(release_rx)),
            _host_dropped: dropped_tx,
        });
        let collector = KvEventCollector::new(host);
        let load_sink = Arc::new(IgnoredLoads);
        collector.set_load_sink(&load_sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        if refused_first {
            // The refused task listens once it streams its loads: a place of its model
            // is said, and it enrolls again for it.
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("the refused task subscribes for its loads");
            let place = (Arc::from(UNKNOWN_MODEL_ID), Arc::default());
            let _ = collector.freed_places.send(place);
        }

        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("task enters re-enroll under slot lock")
            .expect("re-enroll signal sent");

        // Drop runs while the task holds the slot lock inside `enroll`, so `try_lock` fails.
        drop(collector);
        let _ = release_tx.send(());

        tokio::time::timeout(Duration::from_secs(2), dropped_rx.changed())
            .await
            .expect("task exits after collector drops during re-enroll")
            .expect_err("host drops once task exits");

        assert_eq!(
            open_calls.load(Ordering::SeqCst),
            1,
            "task must not open a second feed after collector drop"
        );
        assert_eq!(
            engine.calls().len(),
            subscribe_calls,
            "task must not open another stream after collector drop"
        );
        drop(load_sink);
    }

    /// Without a load sink, a failed relay still backs off and reopens fresh feeds until recovery.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_relay_without_load_sink_reopens_events_until_recovery() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::{kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent},
            test_support::{Script, ScriptedEngine},
        };

        struct RecordingSink {
            admitted: mpsc::UnboundedSender<(usize, u64)>,
            removed: mpsc::UnboundedSender<usize>,
        }

        impl KvEventSink for RecordingSink {
            type Batch = KvEventBatch;
            type Id = usize;

            fn admit(
                &self,
                id: usize,
                _rank: u16,
                facts: BatchFacts,
                _batch: &KvEventBatch,
            ) -> BatchOutcome {
                let _ = self.admitted.send((id, facts.sequence));
                BatchOutcome::Applied
            }

            fn reconnected(&self, _id: usize) {}
            fn resync(&self, _id: usize, _rank: Option<u16>, _reason: ResyncReason) {}
            fn cursor(&self, _id: usize, _rank: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, id: usize) {
                let _ = self.removed.send(id);
            }
            fn block_size(&self, _model: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _model: &str, _size: u32) {}
        }

        struct ReopeningHost {
            next_id: AtomicUsize,
            sink: Arc<RecordingSink>,
        }

        impl KvEventHost for ReopeningHost {
            type Sink = RecordingSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<RecordingSink>> {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                Some((Arc::clone(&self.sink), id))
            }
        }

        let event_batch = KvEventBatch {
            sequence_number: 1,
            events: vec![KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 1,
                        token_ids: vec![0, 1, 2, 3],
                        block_size: 4,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::failed_precondition("relay down 1")),
            Script::Refuse(Status::failed_precondition("relay down 2")),
            Script::StreamOpen(vec![Ok(event_batch)]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:31");

        let (admit_tx, mut admit_rx) = mpsc::unbounded_channel();
        let (removed_tx, mut removed_rx) = mpsc::unbounded_channel();
        let host = Arc::new(ReopeningHost {
            next_id: AtomicUsize::new(0),
            sink: Arc::new(RecordingSink {
                admitted: admit_tx,
                removed: removed_tx,
            }),
        });
        let collector = KvEventCollector::new(host);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("first failed feed removed")
                .expect("removed channel open"),
            1
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("second failed feed removed")
                .expect("removed channel open"),
            2
        );
        let (feed_id, seq) = tokio::time::timeout(Duration::from_secs(5), admit_rx.recv())
            .await
            .expect("third reopened feed admits batch")
            .expect("admit channel open");
        assert_eq!((feed_id, seq), (3, 1));
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| !totals.unavailable),
            "unavailable clears once events reconnect"
        );
        collector.on_worker_removed(worker.url()).await;
    }
}
