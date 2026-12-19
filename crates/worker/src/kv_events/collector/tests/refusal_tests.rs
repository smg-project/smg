use std::{
    collections::HashMap,
    sync::{atomic::AtomicUsize, mpsc},
    time::Instant,
};

use tokio::sync::Notify;
use tonic::Status;

use super::*;
use crate::{
    common_proto::EngineLoad,
    model_card::ModelCard,
    test_support::{Script, ScriptedEngine},
};

/// A sink with `places` places a model. A place is free again once the sink
/// has heard that its worker left.
struct Places {
    places: usize,
    /// The model and the worker of each place taken, by the place's id.
    taken: parking_lot::Mutex<HashMap<usize, (String, String)>>,
    next_id: AtomicUsize,
    /// What the next `removed` waits for before it frees its place.
    removal_held: parking_lot::Mutex<Option<mpsc::Receiver<()>>>,
    /// Told once a held `removed` is in the sink.
    removing: Notify,
}

impl Places {
    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        let taken = self.taken.lock();
        taken.values().any(|(_, url)| url == worker.url())
    }

    /// Hold the next `removed` in the sink until the sender is used.
    fn hold_removal(&self) -> mpsc::Sender<()> {
        let (release, held) = mpsc::channel();
        *self.removal_held.lock() = Some(held);
        release
    }
}

impl KvEventSink for Places {
    type Batch = KvEventBatch;
    type Id = usize;

    fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
        BatchOutcome::Skipped
    }

    fn reconnected(&self, _: usize) {}

    fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {}

    fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
        None
    }

    fn removed(&self, id: usize) {
        let held = self.removal_held.lock().take();
        if let Some(held) = held {
            self.removing.notify_one();
            let _ = held.recv();
        }
        self.taken.lock().remove(&id);
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn set_block_size(&self, _: &str, _: u32) {}
}

/// A host over [`Places`] that answers `LoadsOnly` where no place of the
/// worker's model is left, and notes what the collector asks of it.
struct PlacesHost {
    sink: Arc<Places>,
    calls: parking_lot::Mutex<Vec<String>>,
    /// Whether the host refuses its next open whatever places are free, as
    /// where another add takes the place first.
    refuses_next: AtomicBool,
    /// The worker the host skips from now on, as one whose registration it
    /// no longer holds.
    skips: parking_lot::Mutex<Option<String>>,
    /// What the next refusal or skip waits for before the host answers it.
    refusal_held: parking_lot::Mutex<Option<mpsc::Receiver<()>>>,
    /// Told once the host has given no place and holds its answer.
    refusing: Notify,
    /// The collector, once a case hands it over: the host's next `enroll`
    /// drops it, under the turn of the slot lock its caller holds.
    drops_at_enroll: parking_lot::Mutex<Option<Arc<KvEventCollector<PlacesHost>>>>,
}

impl PlacesHost {
    /// How many of the host's calls begin with `prefix`.
    fn said(&self, prefix: &str) -> usize {
        let calls = self.calls.lock();
        calls.iter().filter(|call| call.starts_with(prefix)).count()
    }

    /// Hold the next refusal or skip in the host until the sender is used.
    fn hold_refusal(&self) -> mpsc::Sender<()> {
        let (answer, held) = mpsc::channel();
        *self.refusal_held.lock() = Some(held);
        answer
    }

    /// Wait where a case holds this answer, which gives no place.
    fn answer_when_released(&self) {
        let held = self.refusal_held.lock().take();
        if let Some(held) = held {
            self.refusing.notify_one();
            let _ = held.recv();
        }
    }
}

impl KvEventHost for PlacesHost {
    type Sink = Places;
    type Ticket = ();

    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) {
        let call = format!("enroll {model} {}", worker.url());
        self.calls.lock().push(call);
        let dropped = self.drops_at_enroll.lock().take();
        if dropped.is_some() {
            self.calls.lock().push("drop".to_string());
        }
    }

    fn open(&self, (): (), worker: &Arc<dyn Worker>, model: &str) -> Option<KvEventFeed<Places>> {
        let refuses = self.refuses_next.swap(false, Ordering::Relaxed);
        let place = {
            let mut taken = self.sink.taken.lock();
            let of_model = taken.values().filter(|(taker, _)| taker == model).count();
            (!refuses && of_model < self.sink.places).then(|| {
                let id = self.sink.next_id.fetch_add(1, Ordering::Relaxed);
                taken.insert(id, (model.to_string(), worker.url().to_string()));
                id
            })
        };
        let answer = if place.is_some() { "open" } else { "refuse" };
        let call = format!("{answer} {model} {}", worker.url());
        self.calls.lock().push(call);
        if place.is_none() {
            self.answer_when_released();
        }
        place.map(|id| (Arc::clone(&self.sink), id))
    }

    fn open_stream(
        &self,
        ticket: (),
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> KvEventOpen<Places> {
        if self.skips.lock().as_deref() == Some(worker.url()) {
            let call = format!("skip {model} {}", worker.url());
            self.calls.lock().push(call);
            self.answer_when_released();
            return KvEventOpen::Skip;
        }
        self.open(ticket, worker, model)
            .map_or(KvEventOpen::LoadsOnly, KvEventOpen::Feed)
    }
}

/// A collector over a host whose sink has one place a model.
fn one_place_a_model() -> (Arc<PlacesHost>, Arc<KvEventCollector<PlacesHost>>) {
    let host = Arc::new(PlacesHost {
        sink: Arc::new(Places {
            places: 1,
            taken: parking_lot::Mutex::default(),
            next_id: AtomicUsize::new(0),
            removal_held: parking_lot::Mutex::default(),
            removing: Notify::new(),
        }),
        calls: parking_lot::Mutex::default(),
        refuses_next: AtomicBool::new(false),
        skips: parking_lot::Mutex::default(),
        refusal_held: parking_lot::Mutex::default(),
        refusing: Notify::new(),
        drops_at_enroll: parking_lot::Mutex::default(),
    });
    let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
    (host, collector)
}

/// Add `worker` for its events and wait until the host has given it a place.
async fn placed(
    host: &PlacesHost,
    collector: &KvEventCollector<PlacesHost>,
    worker: &Arc<dyn Worker>,
) {
    collector
        .on_worker_added(worker, SubscriptionKind::Events)
        .await;
    wait_until("the host gives the worker a place", || {
        host.sink.holds(worker)
    })
    .await;
}

/// Add `worker` for its events and wait until the host has refused it.
async fn refused(
    host: &PlacesHost,
    collector: &KvEventCollector<PlacesHost>,
    worker: &Arc<dyn Worker>,
) {
    let refusals = host.said("refuse");
    collector
        .on_worker_added(worker, SubscriptionKind::Events)
        .await;
    wait_until("the host refuses the worker", || {
        host.said("refuse") > refusals
    })
    .await;
}

/// A gRPC worker of `model` at `url` that never connects.
fn worker_of(model: &str, url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

/// Whether each subscribe call of `engine` asked for load records alone,
/// read once the engine has had `count` calls.
async fn loads_only_calls(engine: &ScriptedEngine, count: usize) -> Vec<bool> {
    let calls = tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count))
        .await
        .expect("the engine is subscribed to");
    calls.iter().map(|request| request.loads_only).collect()
}

/// A worker the host refused for want of a place is asked for again once a
/// place of its model frees: the task enrolls it again and the host opens its
/// place.
#[tokio::test]
async fn a_refused_enrollment_is_tried_again_once_a_place_of_its_model_frees() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:40");
    let waiting = unconnected_grpc_worker_at("grpc://127.0.0.1:41");
    placed(&host, &collector, &holder).await;
    refused(&host, &collector, &waiting).await;

    collector.on_worker_removed(holder.url()).await;

    wait_until("the refused worker takes the freed place", || {
        host.sink.holds(&waiting)
    })
    .await;
    assert_eq!(
        host.calls.lock()[2..],
        [
            "enroll unknown grpc://127.0.0.1:41",
            "refuse unknown grpc://127.0.0.1:41",
            "enroll unknown grpc://127.0.0.1:41",
            "open unknown grpc://127.0.0.1:41",
        ],
        "one more enrollment, at the freed place"
    );
    collector.stop().await;
}

/// The same with the retirement first. A worker added while the sink still
/// clears another worker's place is refused, since an add waits for a removal
/// under its own address alone, and takes the place once the sink lets it go.
#[tokio::test]
async fn an_enrollment_refused_during_a_retirement_is_tried_again_at_its_end() {
    let (host, collector) = one_place_a_model();
    let leaving = unconnected_grpc_worker_at("grpc://127.0.0.1:42");
    let waiting = unconnected_grpc_worker_at("grpc://127.0.0.1:43");
    placed(&host, &collector, &leaving).await;

    let release = host.sink.hold_removal();
    #[expect(clippy::disallowed_methods, reason = "the removal is awaited below")]
    let removal = tokio::spawn({
        let collector = Arc::clone(&collector);
        let url = leaving.url().to_string();
        async move { collector.on_worker_removed(&url).await }
    });
    host.sink.removing.notified().await;
    refused(&host, &collector, &waiting).await;
    assert!(host.sink.holds(&leaving), "the place is not free yet");

    release.send(()).expect("the sink waits for the release");
    removal.await.expect("removal task");
    wait_until("the refused worker takes the freed place", || {
        host.sink.holds(&waiting)
    })
    .await;
    collector.stop().await;
}

/// A place can free while the host still answers a refusal. The task listens
/// for freed places from before its open, so it hears of that one and asks
/// again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_place_freed_while_the_host_refuses_an_open_is_not_missed() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:44");
    let late = unconnected_grpc_worker_at("grpc://127.0.0.1:45");
    placed(&host, &collector, &holder).await;

    let answer = host.hold_refusal();
    collector
        .on_worker_added(&late, SubscriptionKind::Events)
        .await;
    host.refusing.notified().await;
    collector.on_worker_removed(holder.url()).await;
    assert!(!host.sink.holds(&holder), "the place freed meanwhile");
    answer.send(()).expect("the host waits to answer");

    wait_until("the worker refused late takes the freed place", || {
        host.sink.holds(&late)
    })
    .await;
    collector.stop().await;
}

/// A freed place is asked for once: one refused worker of its model enrolls
/// again and takes it, and the other is asked for at the next place.
#[tokio::test]
async fn a_freed_place_asks_for_one_refused_worker_of_its_model() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:46");
    let waiting = [
        unconnected_grpc_worker_at("grpc://127.0.0.1:47"),
        unconnected_grpc_worker_at("grpc://127.0.0.1:48"),
    ];
    placed(&host, &collector, &holder).await;
    for worker in &waiting {
        refused(&host, &collector, worker).await;
    }

    collector.on_worker_removed(holder.url()).await;
    wait_until("a refused worker takes the freed place", || {
        waiting.iter().any(|worker| host.sink.holds(worker))
    })
    .await;
    let (first, second) = if host.sink.holds(&waiting[0]) {
        (0, 1)
    } else {
        (1, 0)
    };
    collector.on_worker_removed(waiting[first].url()).await;
    wait_until("the other takes the next freed place", || {
        host.sink.holds(&waiting[second])
    })
    .await;
    assert_eq!(
        (host.said("enroll"), host.said("refuse")),
        (5, 2),
        "one enrollment for each freed place, and none in vain"
    );
    collector.stop().await;
}

/// The host may refuse again: another add can take the freed place first.
/// The task then keeps the loads stream it has. Its engine sees one
/// loads-only subscription, and the events one once a place is its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_refused_again_keeps_its_loads_stream() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:53");
    let next_holder = unconnected_grpc_worker_at("grpc://127.0.0.1:54");
    let engine = ScriptedEngine::new(Script::Open);
    let waiting = engine.worker("grpc://127.0.0.1:55");
    placed(&host, &collector, &holder).await;
    refused(&host, &collector, &waiting).await;
    assert_eq!(loads_only_calls(&engine, 1).await, [true]);

    host.refuses_next.store(true, Ordering::Relaxed);
    collector.on_worker_removed(holder.url()).await;
    wait_until("the host refuses the worker again", || {
        host.said("refuse unknown grpc://127.0.0.1:55") == 2
    })
    .await;
    placed(&host, &collector, &next_holder).await;
    collector.on_worker_removed(next_holder.url()).await;
    wait_until("the worker takes the next freed place", || {
        host.sink.holds(&waiting)
    })
    .await;
    assert_eq!(
        loads_only_calls(&engine, 2).await,
        [true, false],
        "refused again, it did not subscribe for its loads a second time"
    );
    collector.stop().await;
}

/// An engine may publish its events and serve no load records alone. Its
/// worker, refused for want of a place, is then left with no stream, and
/// still takes the place that frees: it asks its engine for its events then,
/// and for its loads never again.
#[tokio::test(start_paused = true)]
async fn a_refused_worker_whose_engine_streams_no_loads_alone_takes_a_freed_place() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:62");
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::Refuse(Status::unimplemented("no load records"))),
    });
    let waiting = engine.worker("grpc://127.0.0.1:63");
    placed(&host, &collector, &holder).await;
    refused(&host, &collector, &waiting).await;
    // The paused clock runs past every reconnect delay: a worker that asked
    // its engine again for its loads would have asked by now.
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert_eq!(
        loads_only_calls(&engine, 1).await,
        [true],
        "its loads asked for once, and not again while it waits"
    );

    collector.on_worker_removed(holder.url()).await;
    wait_until("the worker with no stream takes the freed place", || {
        host.sink.holds(&waiting)
    })
    .await;
    assert_eq!(
        loads_only_calls(&engine, 2).await,
        [true, false],
        "its events at the freed place, and its loads asked for once"
    );
    collector.stop().await;
}

/// A host may skip a worker it refused before, as one whose registration it
/// no longer holds. The retry then ends the subscription, as a skipped first
/// open does, and the place it asked for is said again: the next refused
/// worker of the model takes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retry_the_host_skips_ends_the_subscription_and_says_the_place_again() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:65");
    let skipped = unconnected_grpc_worker_at("grpc://127.0.0.1:66");
    let next = unconnected_grpc_worker_at("grpc://127.0.0.1:67");
    placed(&host, &collector, &holder).await;
    refused(&host, &collector, &skipped).await;

    // The skipped worker's retry is held in the host with the place marked,
    // and the next worker is refused meanwhile: it listens from then on.
    *host.skips.lock() = Some(skipped.url().to_string());
    let answer = host.hold_refusal();
    collector.on_worker_removed(holder.url()).await;
    tokio::time::timeout(Duration::from_secs(5), host.refusing.notified())
        .await
        .expect("the retry reaches the host");
    host.refuses_next.store(true, Ordering::Relaxed);
    refused(&host, &collector, &next).await;
    answer.send(()).expect("the host waits to answer");

    wait_until("the next refused worker takes the place said again", || {
        host.sink.holds(&next)
    })
    .await;
    let mut ended = false;
    for _ in 0..200 {
        ended = collector.task_ended(skipped.url()).await;
        if ended {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(ended, "the skipped retry ends the worker's subscription");
    collector.stop().await;
}

/// Hand the collector to the host and let go of the slot lock, for which
/// tasks wait: the first of them enrolls, and the host drops the collector
/// under that turn of the lock. What the host is asked to open behind the
/// drop, read once every task has ended.
async fn asked_to_open_behind_a_drop_at_the_next_enroll(
    host: &Arc<PlacesHost>,
    collector: Arc<KvEventCollector<PlacesHost>>,
    turn: tokio::sync::OwnedMutexGuard<Slots<Slot>>,
) -> Vec<String> {
    *host.drops_at_enroll.lock() = Some(collector);
    drop(turn);
    wait_until("the tasks of the dropped collector end", || {
        Arc::strong_count(host) == 1
    })
    .await;
    let calls = host.calls.lock();
    let dropped = calls.iter().position(|call| call == "drop");
    let behind = &calls[dropped.expect("an enroll dropped the collector") + 1..];
    let opens = behind.iter().filter(|call| !call.starts_with("enroll"));
    opens.cloned().collect()
}

/// Dropping the collector while a task holds the slot lock to enroll again
/// for a freed place stops that task without opening. A second listener
/// waits for the lock behind it with the slot map in hand, so the map still
/// lives when the first lets the lock go: what stops the first is the
/// stopped flag, not the map's end. On this runtime's one thread the second
/// cannot run between the first's turn and its open.
#[tokio::test]
async fn dropping_collector_during_a_retrys_enroll_stops_the_task_without_opening() {
    let (host, collector) = one_place_a_model();
    let listeners = [
        unconnected_grpc_worker_at("grpc://127.0.0.1:68"),
        unconnected_grpc_worker_at("grpc://127.0.0.1:69"),
    ];
    for listener in &listeners {
        host.refuses_next.store(true, Ordering::Relaxed);
        refused(&host, &collector, listener).await;
    }

    let turn = Arc::clone(&collector.worker_handles).lock_owned().await;
    let place = (Arc::from(UNKNOWN_MODEL_ID), Arc::default());
    let _ = collector.freed_places.send(place);
    // The map is held by the collector, by this case and by each waiting task.
    wait_until("both listeners wait for the slot lock", || {
        Arc::strong_count(&collector.worker_handles) == 4
    })
    .await;

    let asked = asked_to_open_behind_a_drop_at_the_next_enroll(&host, collector, turn).await;
    assert_eq!(
        asked,
        Vec::<String>::new(),
        "the retry asks the host for no place behind the drop"
    );
}

/// The same for a task that enrolls again to reopen, a backoff behind its
/// relay's failure: it comes to the lock first, and a listener of another
/// model waits behind it with the slot map in hand.
#[tokio::test]
async fn dropping_collector_during_a_reopens_enroll_stops_the_task_behind_a_listener() {
    let (host, collector) = one_place_a_model();
    let listener = worker_of("other", "grpc://127.0.0.1:70");
    host.refuses_next.store(true, Ordering::Relaxed);
    refused(&host, &collector, &listener).await;
    let relay_down = Script::Refuse(Status::failed_precondition("the relay is down"));
    let reopening = ScriptedEngine::new(relay_down).worker("grpc://127.0.0.1:71");

    // The relay's failure gives the worker's place up. That removal can wait
    // on the process-wide permits, so it is awaited here with no bound: the
    // timed waits below are for the reopen's backoff alone.
    let release = host.sink.hold_removal();
    collector
        .on_worker_added(&reopening, SubscriptionKind::Events)
        .await;
    host.sink.removing.notified().await;
    let turn = Arc::clone(&collector.worker_handles).lock_owned().await;
    release.send(()).expect("the sink waits for the release");
    wait_until("the reopen waits for the slot lock", || {
        Arc::strong_count(&collector.worker_handles) == 3
    })
    .await;
    let place = (Arc::from("other"), Arc::default());
    let _ = collector.freed_places.send(place);
    wait_until("the listener waits behind the reopen", || {
        Arc::strong_count(&collector.worker_handles) == 4
    })
    .await;

    let asked = asked_to_open_behind_a_drop_at_the_next_enroll(&host, collector, turn).await;
    assert_eq!(
        asked,
        Vec::<String>::new(),
        "the reopen asks the host for no place behind the drop"
    );
}

/// Dropping the collector ahead of a task's first open stops the task
/// without opening. This case holds the slot lock as a task holds it to
/// enroll, so the drop cannot take the lock and stops no task itself.
#[tokio::test]
async fn dropping_collector_ahead_of_a_first_open_stops_the_task_without_opening() {
    let (host, collector) = one_place_a_model();
    let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:72");
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    let turn = Arc::clone(&collector.worker_handles)
        .try_lock_owned()
        .expect("no task holds the slot lock");
    drop(collector);
    drop(turn);

    wait_until("the task ends", || Arc::strong_count(&host) == 1).await;
    assert_eq!(
        host.said("open"),
        0,
        "the task asks the host for no place behind the drop"
    );
}

/// A load sink that drops its records: with one, a worker whose engine serves
/// no events streams its loads on.
struct DroppedLoads;

impl PushedLoadSink for DroppedLoads {
    fn push_load(self: Arc<Self>, _: &Arc<dyn Worker>, _: i32, _: &EngineLoad, _: Instant) {}

    fn stream_connected(&self, _: &Arc<dyn Worker>) {}
}

/// A worker whose engine serves no events gives its place up and streams its
/// loads on for as long as it is registered. The place is said freed when the
/// sink lets it go, not when that stream ends: a refused worker takes it
/// meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_place_given_up_ahead_of_a_loads_fallback_is_asked_for_at_once() {
    let (host, collector) = one_place_a_model();
    let loads = Arc::new(DroppedLoads);
    collector.set_load_sink(&loads);
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Refuse(Status::unimplemented("no KV events"))),
        loads: Box::new(Script::Open),
    });
    let without_events = engine.worker("grpc://127.0.0.1:56");
    let waiting = unconnected_grpc_worker_at("grpc://127.0.0.1:57");

    let release = host.sink.hold_removal();
    collector
        .on_worker_added(&without_events, SubscriptionKind::Events)
        .await;
    host.sink.removing.notified().await;
    refused(&host, &collector, &waiting).await;
    release.send(()).expect("the sink waits for the release");

    wait_until("the refused worker takes the place given up", || {
        host.sink.holds(&waiting)
    })
    .await;
    assert_eq!(
        loads_only_calls(&engine, 2).await,
        [false, true],
        "the worker without events streams its loads on"
    );
    collector.stop().await;
}

/// A relay failure gives the worker's place up, and another add can take it
/// before the task reopens. The reopen is then refused, and is asked for again
/// like a first open once a place frees.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reopen_refused_after_a_relay_failure_is_tried_again_once_a_place_frees() {
    let (host, collector) = one_place_a_model();
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("the relay is down")),
        Script::Open,
    ]));
    let failing = engine.worker("grpc://127.0.0.1:60");
    let next_holder = unconnected_grpc_worker_at("grpc://127.0.0.1:61");

    let release = host.sink.hold_removal();
    collector
        .on_worker_added(&failing, SubscriptionKind::Events)
        .await;
    host.sink.removing.notified().await;
    host.refuses_next.store(true, Ordering::Relaxed);
    release.send(()).expect("the sink waits for the release");
    wait_until("the host refuses the reopen", || {
        host.said("refuse unknown grpc://127.0.0.1:60") == 1
    })
    .await;

    placed(&host, &collector, &next_holder).await;
    collector.on_worker_removed(next_holder.url()).await;
    wait_until("the worker takes the freed place", || {
        host.sink.holds(&failing)
    })
    .await;
    assert_eq!(
        loads_only_calls(&engine, 3).await,
        [false, true, false],
        "events, loads alone while refused, then events again"
    );
    collector.stop().await;
}

/// A listener that falls further behind than the channel keeps is told only
/// that it lagged. It cannot name the places it missed, so it asks the host
/// again whatever their models were.
#[tokio::test]
async fn a_listener_that_lagged_asks_again_whatever_the_places_were() {
    let (host, collector) = one_place_a_model();
    let holder = unconnected_grpc_worker_at("grpc://127.0.0.1:58");
    let waiting = unconnected_grpc_worker_at("grpc://127.0.0.1:59");
    placed(&host, &collector, &holder).await;
    refused(&host, &collector, &waiting).await;

    // On this runtime's one thread the listener is not polled between sends.
    for _ in 0..=FREED_PLACES_KEPT {
        let place = (Arc::from("another"), Arc::default());
        let _ = collector.freed_places.send(place);
    }
    wait_until("the listener asks the host again", || {
        host.said("refuse unknown grpc://127.0.0.1:59") == 2
    })
    .await;
    collector.stop().await;
}

/// A freed place asks for the refused workers of its own model alone: the
/// refused worker of another model is asked for again only when a place of
/// that model frees.
#[tokio::test]
async fn a_freed_place_asks_for_no_worker_of_another_model_again() {
    let (host, collector) = one_place_a_model();
    let of_one = worker_of("one", "grpc://127.0.0.1:49");
    let of_other = [
        worker_of("other", "grpc://127.0.0.1:50"),
        worker_of("other", "grpc://127.0.0.1:51"),
    ];
    placed(&host, &collector, &of_one).await;
    placed(&host, &collector, &of_other[0]).await;
    refused(&host, &collector, &of_other[1]).await;

    collector.on_worker_removed(of_one.url()).await;
    collector.on_worker_removed(of_other[0].url()).await;
    wait_until(
        "the refused worker takes the place of its own model",
        || host.sink.holds(&of_other[1]),
    )
    .await;
    assert_eq!(
        host.said("refuse other grpc://127.0.0.1:51"),
        1,
        "the place of the first model asked nothing for the other model's worker"
    );
    collector.stop().await;
}
