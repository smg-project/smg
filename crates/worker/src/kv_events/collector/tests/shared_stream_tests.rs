//! The collector's cases of the stream that several workers share: the rank
//! workers of one engine that ask for its load records.

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    sync::atomic::AtomicUsize,
    time::Instant,
};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tonic::Status;

use super::*;
use crate::{
    common_proto::EngineLoad,
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{StallReason, WorkerMetadata},
        error::WorkerResult,
    },
    kv_events::{port::ResyncWatch, stats::KvBatchDisposition},
    load::monitor::WorkerMonitor,
    registry::Generation,
    test_support::{no_health_check, Script, ScriptedEngine},
    worker::{ProfileOptions, WorkerLoadResponse, WorkerStatus},
};

#[derive(Clone, Debug, Default)]
struct FedEngine(Arc<Fed>);

#[derive(Debug, Default)]
struct Fed {
    streams: parking_lot::Mutex<Vec<(Option<usize>, mpsc::UnboundedSender<KvEventBatch>)>>,
    filters: parking_lot::Mutex<Vec<Option<usize>>>,
    cached: parking_lot::Mutex<Vec<(i32, u32)>>,
    calls: AtomicUsize,
}

impl FedEngine {
    fn rank(&self, base: &str, rank: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .dp_config(rank, 4)
                .build(),
        )
    }

    fn zmq_rank(&self, base: &str, rank: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .dp_config(rank, 2)
                .build(),
        )
    }

    fn set_cached(&self, entries: &[(i32, u32)]) {
        *self.0.cached.lock() = entries.to_vec();
    }

    fn filters(&self) -> Vec<Option<usize>> {
        self.0.filters.lock().clone()
    }

    fn calls(&self) -> usize {
        self.0.calls.load(Ordering::Relaxed)
    }

    fn open(&self) -> usize {
        let mut streams = self.0.streams.lock();
        streams.retain(|(_, stream)| !stream.is_closed());
        streams.len()
    }

    fn send(&self, rank: i32, running: u32) {
        let batch = load_of(rank, running);
        for (only, stream) in self.0.streams.lock().iter() {
            if only.is_none_or(|only| i32::try_from(only) == Ok(rank)) {
                let _ = stream.send(batch.clone());
            }
        }
    }

    fn send_load(&self, rank: i32, load: EngineLoad) {
        let batch = KvEventBatch {
            dp_rank: Some(rank),
            load: Some(load),
            ..Default::default()
        };
        for (only, stream) in self.0.streams.lock().iter() {
            if only.is_none_or(|only| i32::try_from(only) == Ok(rank)) {
                let _ = stream.send(batch.clone());
            }
        }
    }
}

fn load_of(rank: i32, running: u32) -> KvEventBatch {
    KvEventBatch {
        dp_rank: Some(rank),
        load: Some(EngineLoad {
            running_requests: running,
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn unserved<T>() -> Result<T, Status> {
    Err(Status::unimplemented(
        "the fed engine serves load records alone",
    ))
}

#[async_trait]
impl EngineConnection for FedEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        unserved()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        unserved()
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn subscribe_kv_events(&self, _: u64) -> Result<tonic::Streaming<KvEventBatch>, Status> {
        unserved()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records_for(None).await
    }

    async fn subscribe_load_records_for(
        &self,
        only: Option<usize>,
    ) -> Result<LoadRecordStream, Status> {
        let (stream, records) = mpsc::unbounded_channel();
        for &(rank, running) in self.0.cached.lock().iter() {
            if only.is_none_or(|pin| i32::try_from(pin) == Ok(rank)) {
                let _ = stream.send(load_of(rank, running));
            }
        }
        self.0.streams.lock().push((only, stream));
        self.0.filters.lock().push(only);
        self.0.calls.fetch_add(1, Ordering::Relaxed);
        Ok(Box::pin(futures::stream::unfold(
            records,
            |mut records| async move { records.recv().await.map(|batch| (Ok(batch), records)) },
        )))
    }
}

#[async_trait]
impl EngineConnector for FedEngine {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

fn object(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).addr()
}

#[derive(Default)]
struct Reached(parking_lot::Mutex<Vec<(usize, i32, u32)>>);

impl Reached {
    fn records(&self) -> Vec<(usize, i32, u32)> {
        self.0.lock().clone()
    }
}

impl PushedLoadSink for Reached {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        _received_at: Instant,
    ) {
        let reached = (object(worker), dp_rank, record.running_requests);
        self.0.lock().push(reached);
    }

    fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
}

async fn records(reached: &Reached, count: usize) -> Vec<(usize, i32, u32)> {
    wait_until("the records reach the sink", || {
        reached.records().len() >= count
    })
    .await;
    reached.records()
}

async fn reach(collector: &KvEventCollector<RecordingHost>, url: &str) -> Vec<usize> {
    let handles = collector.worker_handles.lock().await;
    let Some(Slot::Active(sub)) = handles.get(handles.key_of(url).unwrap_or(url)) else {
        return Vec::new();
    };
    let roster = sub.roster.upgrade().expect("the stream's task runs");
    let mut reached: Vec<_> = roster.load().all().iter().map(object).collect();
    reached.sort_unstable();
    reached
}

fn objects<'a>(workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>) -> Vec<usize> {
    let mut objects: Vec<_> = workers.into_iter().map(object).collect();
    objects.sort_unstable();
    objects
}

struct Bed {
    collector: KvEventCollector<RecordingHost>,
    engine: FedEngine,
    reached: Arc<Reached>,
    ranks: Vec<Arc<dyn Worker>>,
}

impl Bed {
    async fn of(base: &str, ranks: usize) -> Self {
        let engine = FedEngine::default();
        let collector = new_collector();
        let reached = Arc::new(Reached::default());
        collector.set_load_sink(&reached);
        let ranks: Vec<_> = (0..ranks).map(|rank| engine.rank(base, rank)).collect();
        for worker in &ranks {
            collector
                .on_worker_added(worker, SubscriptionKind::Loads)
                .await;
        }
        wait_until("a stream of the engine opens", || engine.open() >= 1).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        Self {
            collector,
            engine,
            reached,
            ranks,
        }
    }

    fn at(worker: &Arc<dyn Worker>, rank: i32, running: u32) -> (usize, i32, u32) {
        (object(worker), rank, running)
    }

    async fn reached(&self, count: usize) -> Vec<(usize, i32, u32)> {
        records(&self.reached, count).await
    }

    fn carries(worker: &Arc<dyn Worker>) -> bool {
        let state = worker.runtime_state();
        state.is_some_and(|state| state.kv_event_totals().is_some())
    }
}

#[tokio::test]
async fn the_rank_workers_of_an_engine_share_one_stream_of_load_records() {
    let bed = Bed::of("grpc://shared-one:9000", 4).await;
    for rank in 0..4 {
        bed.engine.send(rank, 10 + rank as u32);
    }
    let mut reached = bed.reached(4).await;
    reached.sort_by_key(|&(_, rank, _)| rank);
    let expected: Vec<_> = (0..4)
        .map(|rank| Bed::at(&bed.ranks[rank], rank as i32, 10 + rank as u32))
        .collect();
    assert_eq!(reached, expected, "each rank's record at its own worker");

    let totals = bed.ranks.iter().filter_map(|worker| {
        let state = worker.runtime_state()?;
        state.kv_event_totals()
    });
    let received: u64 = totals
        .map(|totals| totals.batches[KvBatchDisposition::LoadOnly as usize])
        .sum();
    assert_eq!(
        (bed.engine.calls(), received),
        (1, 4),
        "subscribe calls, and batches received for the four records"
    );
    bed.collector.stop().await;
}

#[tokio::test]
async fn a_rank_joins_a_running_stream_with_no_second_stream() {
    let base = "grpc://shared-joins:9000";
    let bed = Bed::of(base, 1).await;
    // Rank 2 is not registered: its record reaches nobody. Rank 0's record
    // behind it says that the stream has passed it.
    bed.engine.send(2, 20);
    bed.engine.send(0, 5);
    assert_eq!(bed.reached(1).await, [Bed::at(&bed.ranks[0], 0, 5)]);

    let late = bed.engine.rank(base, 2);
    let timeline_runs = || {
        let (state, now) = (late.runtime_state(), Instant::now());
        state.is_some_and(|state| state.load_at_window(now, now).is_some())
    };
    assert!(!timeline_runs());
    bed.collector
        .on_worker_added(&late, SubscriptionKind::Loads)
        .await;
    assert!(
        timeline_runs(),
        "the rank's load timeline runs ahead of its first record"
    );
    bed.engine.send(2, 21);
    assert_eq!(bed.reached(2).await[1], Bed::at(&late, 2, 21));
    assert_eq!(bed.engine.calls(), 1, "the rank joined the running stream");
    let (carried, joined) = (
        bed.collector.slot_ids(bed.ranks[0].url()).await,
        bed.collector.slot_ids(late.url()).await,
    );
    assert_eq!(carried, joined, "one slot for the engine's ranks");
    bed.collector.stop().await;
}

#[tokio::test]
async fn a_ranks_removal_returns_after_the_end_of_the_stream_that_reaches_it() {
    let bed = Bed::of("grpc://shared-waits:9000", 3).await;
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    // One poll: the carrier leaves and its stream is told to stop. The task
    // has not run since, and a record of rank 1 stands ready on its stream.
    let mut carrier = std::pin::pin!(bed.collector.on_worker_removed(bed.ranks[0].url()));
    assert!(std::future::Future::poll(carrier.as_mut(), &mut cx).is_pending());
    bed.engine.send(1, 7);
    let mut sibling = std::pin::pin!(bed.collector.on_worker_removed(bed.ranks[1].url()));
    assert!(
        std::future::Future::poll(sibling.as_mut(), &mut cx).is_pending(),
        "the rank's removal waits for the end of the stream that reaches it"
    );
    sibling.await;
    let reached = bed.reached.records();
    carrier.await;

    wait_until("a stream opens for the rank left", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    bed.engine.send(1, 8);
    bed.engine.send(2, 9);
    let after: Vec<_> = bed.reached(reached.len() + 1).await;
    assert_eq!(
        after[reached.len()..],
        [Bed::at(&bed.ranks[2], 2, 9)],
        "no record reaches the rank once its removal is back"
    );
    bed.collector.stop().await;
}

#[tokio::test]
async fn the_stream_starts_again_under_another_rank_when_its_carrier_leaves() {
    let mut bed = Bed::of("grpc://shared-handoff:9000", 4).await;
    assert!(Bed::carries(&bed.ranks[0]) && !Bed::carries(&bed.ranks[1]));
    let carrier = bed.ranks.remove(0);
    let (url, gone) = (carrier.url().to_string(), Arc::downgrade(&carrier));
    drop(carrier);
    bed.collector.on_worker_removed(&url).await;
    assert!(
        gone.upgrade().is_none(),
        "the stream's end released the worker that carried it"
    );
    wait_until("the engine's stream opens again", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    assert!(
        Bed::carries(&bed.ranks[0]) && !Bed::carries(&bed.ranks[1]),
        "the lowest rank left carries the stream"
    );

    for rank in 0..4 {
        bed.engine.send(rank, 30 + rank as u32);
    }
    let expected: Vec<_> = (1..4)
        .map(|rank| Bed::at(&bed.ranks[rank - 1], rank as i32, 30 + rank as u32))
        .collect();
    assert_eq!(
        bed.reached(3).await,
        expected,
        "the ranks left, and nobody for the rank that left"
    );

    let removals = bed.ranks.iter().map(|worker| worker.url());
    futures::future::join_all(removals.map(|url| bed.collector.on_worker_removed(url))).await;
    let tasks = bed.collector.worker_handles.lock().await.values().count();
    assert_eq!(tasks, 0, "no slot holds a task");
    assert_eq!((bed.engine.calls(), bed.engine.open()), (2, 0));
}

#[tokio::test]
async fn the_end_of_a_stream_starts_the_next_with_no_caller_left() {
    let bed = Bed::of("grpc://shared-exit:9000", 4).await;
    let url = bed.ranks[0].url().to_string();
    {
        // One poll: the carrier leaves, its stream is told to stop, and the
        // removal waits for the task's end. An add of the worker behind it
        // waits too. Then both are dropped.
        let mut removal = std::pin::pin!(bed.collector.on_worker_removed(&url));
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
            "the removal waits for the old task to end"
        );
        let add = bed
            .collector
            .on_worker_added(&bed.ranks[0], SubscriptionKind::Loads);
        assert!(std::future::Future::poll(std::pin::pin!(add).as_mut(), &mut cx).is_pending());
    }
    wait_until("the old task's exit starts the next stream", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    assert_eq!(
        reach(&bed.collector, bed.ranks[1].url()).await,
        objects(&bed.ranks[1..]),
        "the add dropped behind the ending stream filed nothing"
    );
    bed.engine.send(1, 41);
    assert_eq!(bed.reached(1).await, [Bed::at(&bed.ranks[1], 1, 41)]);
    bed.collector.stop().await;
}

#[tokio::test]
async fn an_add_dropped_in_its_wait_files_nothing() {
    let base = "grpc://shared-dropped:9000";
    let bed = Bed::of(base, 4).await;
    let carrier = bed.engine.rank(base, 0);
    {
        // One poll: the object it replaces leaves, the stream that one
        // carried is told to stop, and the add waits for the task's end.
        let add = bed
            .collector
            .on_worker_added(&carrier, SubscriptionKind::Loads);
        let mut add = std::pin::pin!(add);
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(add.as_mut(), &mut cx).is_pending(),
            "the add waits for the old task to end"
        );
    }
    wait_until("the old task's exit starts the next stream", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    assert_eq!(
        reach(&bed.collector, bed.ranks[1].url()).await,
        objects(&bed.ranks[1..]),
        "the dropped add filed nothing"
    );
    assert_eq!(bed.collector.slot_ids(carrier.url()).await, (None, None));

    bed.collector
        .on_worker_added(&carrier, SubscriptionKind::Loads)
        .await;
    bed.engine.send(0, 91);
    assert_eq!(bed.reached(1).await, [Bed::at(&carrier, 0, 91)]);
    assert_eq!(
        bed.engine.calls(),
        2,
        "the object joined the running stream"
    );
    bed.collector.stop().await;
}

#[traced_test]
#[tokio::test]
async fn a_re_registered_rank_restarts_the_stream_for_its_new_object() {
    let base = "grpc://shared-again:9000";
    let bed = Bed::of(base, 4).await;
    let again = bed.engine.rank(base, 2);
    bed.collector
        .on_worker_added(&again, SubscriptionKind::Loads)
        .await;
    assert!(logs_contain(
        "Restarting KV event subscription for a re-registered worker"
    ));
    wait_until("the engine's stream opens again", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    assert_eq!(
        reach(&bed.collector, again.url()).await,
        objects([&bed.ranks[0], &bed.ranks[1], &again, &bed.ranks[3]]),
        "the new object in place of the one it replaced"
    );
    bed.engine.send(2, 50);
    assert_eq!(bed.reached(1).await, [Bed::at(&again, 2, 50)]);

    bed.collector
        .on_worker_added(&again, SubscriptionKind::Loads)
        .await;
    assert_eq!(bed.engine.calls(), 2, "the same object again");
    bed.collector.stop().await;
}

#[traced_test]
#[tokio::test]
async fn a_replacement_that_streams_nothing_ends_the_stream_that_reached_its_rank() {
    let base = "grpc://shared-nothing:9000";
    let bed = Bed::of(base, 3).await;
    bed.collector
        .on_worker_added_without_stream(&bed.engine.rank(base, 2))
        .await;
    assert!(logs_contain(
        "Ending the KV event subscription of a replaced worker"
    ));
    wait_until("a stream opens for the ranks left", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    assert_eq!(
        reach(&bed.collector, bed.ranks[0].url()).await,
        objects(&bed.ranks[..2])
    );
    bed.engine.send(2, 60);
    bed.engine.send(1, 61);
    assert_eq!(bed.reached(1).await, [Bed::at(&bed.ranks[1], 1, 61)]);
    bed.collector.stop().await;
}

#[tokio::test]
async fn an_events_stream_shares_the_engines_slot_with_ranks_asking_for_loads() {
    for (base, whole) in [
        ("grpc://shared-events:9000", false),
        ("grpc://shared-whole:9000", true),
    ] {
        let engine = ScriptedEngine::new(Script::Split {
            events: Box::new(Script::StreamOpen(vec![Ok(load_of(1, 71))])),
            loads: Box::new(Script::StreamOpen(vec![Ok(load_of(1, 81))])),
        });
        let collector = new_collector();
        let reached = Arc::new(Reached::default());
        collector.set_load_sink(&reached);
        let events = if whole {
            engine.worker(base)
        } else {
            engine.rank_worker(base, 0, 4)
        };
        let ranks: Vec<_> = (1..4)
            .map(|rank| engine.rank_worker(base, rank, 4))
            .collect();
        collector
            .on_worker_added(&events, SubscriptionKind::Events)
            .await;
        for worker in &ranks {
            collector
                .on_worker_added(worker, SubscriptionKind::Loads)
                .await;
        }
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
            .await
            .expect("the shared events stream subscribes");
        let mut expected = vec![Bed::at(&ranks[0], 1, 71)];
        expected.extend(whole.then(|| Bed::at(&events, 1, 71)));
        expected.sort_unstable();
        records(&reached, expected.len()).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut got = reached.records();
        got.sort_unstable();
        assert_eq!(
            got, expected,
            "{base}: ranks' loads arrive on the events stream"
        );
        let asked: Vec<bool> = engine.calls().iter().map(|(r, _)| r.loads_only).collect();
        assert_eq!(asked, [false], "{base}: one events stream for all ranks");
        let (shared, _) = collector.slot_ids(events.url()).await;
        assert!(shared.is_some());
        for worker in &ranks {
            assert_eq!(collector.slot_ids(worker.url()).await, (shared, None));
        }

        // Removing the events member downgrades the slot to a loads-only stream.
        collector.on_worker_removed(events.url()).await;
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
            .await
            .expect("ranks keep a loads-only stream");
        assert_eq!(
            records(&reached, expected.len() + 1).await[expected.len()],
            Bed::at(&ranks[0], 1, 81)
        );
        let asked: Vec<bool> = engine.calls().iter().map(|(r, _)| r.loads_only).collect();
        assert_eq!(asked, [false, true], "{base}: downgraded to loads-only");
        collector.stop().await;
    }
}

#[tokio::test]
async fn a_rank_changing_kind_upgrades_and_downgrades_the_engines_stream() {
    let base = "grpc://shared-moves:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let collector = new_collector();
    let ranks: Vec<_> = (0..4)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    let stays = ranks[2].url();
    let calls = |count| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count));
    calls(1).await.expect("initial loads stream subscribes");

    let events = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&events, SubscriptionKind::Events)
        .await;
    calls(3)
        .await
        .expect("old loads ends and slot upgrades to one events stream");
    let (shared, _) = collector.slot_ids(stays).await;
    assert_eq!(collector.slot_ids(events.url()).await, (shared, None));
    assert!(
        events
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed),
        "upgraded events member has events_subscribed set"
    );
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &events, &ranks[2], &ranks[3]])
    );

    let back = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&back, SubscriptionKind::Loads)
        .await;
    calls(4)
        .await
        .expect("downgraded to one loads stream for all four ranks");
    let (downgraded, _) = collector.slot_ids(stays).await;
    assert_ne!(downgraded, shared);
    assert_eq!(collector.slot_ids(back.url()).await, (downgraded, None));
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &back, &ranks[2], &ranks[3]])
    );
    assert!(
        !events
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed),
        "leaving events member cleared its events_subscribed flag"
    );

    // Carrier removal dropped on first turn, then replaced for Events with shared runtime.
    {
        let mut removal = std::pin::pin!(collector.on_worker_removed(ranks[0].url()));
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(std::future::Future::poll(removal.as_mut(), &mut cx).is_pending());
    }
    let carrier = engine.rank_worker(base, 0, 4);
    assert!(carrier.inherit_shared_state_from(ranks[0].as_ref()));
    collector
        .on_worker_added(&carrier, SubscriptionKind::Events)
        .await;
    calls(6)
        .await
        .expect("slot upgrades to events under the new carrier");
    let totals = carrier
        .runtime_state()
        .and_then(|state| state.kv_event_totals());
    assert!(
        totals.is_some_and(|totals| totals.events_subscribed),
        "new carrier's events flag stays set after prior loads stream ended"
    );
    collector.stop().await;
}

#[tokio::test]
async fn a_stream_reaches_no_rank_that_the_registry_let_go() {
    let base = "grpc://shared-held:9000";
    let engine = FedEngine::default();
    let collector = new_collector();
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);
    let ranks: Vec<_> = (0..4).map(|rank| engine.rank(base, rank)).collect();
    let mut ids = Vec::new();
    for worker in &ranks[..3] {
        ids.push(registry.register(Arc::clone(worker)).expect("its address"));
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    wait_until("the engine's stream opens", || engine.open() == 1).await;

    assert!(registry.remove(&ids[1]).is_some());
    registry
        .register(Arc::clone(&ranks[3]))
        .expect("its address");
    collector
        .on_worker_added(&ranks[3], SubscriptionKind::Loads)
        .await;
    assert_eq!(
        reach(&collector, ranks[3].url()).await,
        objects([&ranks[0], &ranks[2], &ranks[3]]),
        "the join leaves out the rank that the registry let go"
    );

    assert!(registry.remove(&ids[0]).is_some());
    collector.on_worker_removed(ranks[0].url()).await;
    assert_eq!(
        reach(&collector, ranks[3].url()).await,
        objects(&ranks[2..]),
        "and so does the stream that starts behind the carrier"
    );
    assert!(Bed::carries(&ranks[2]) && !Bed::carries(&ranks[1]));
    collector.stop().await;
}

#[tokio::test]
async fn a_rank_that_joins_starts_an_ended_stream_again() {
    let base = "grpc://shared-ended:9000";
    let refused = || Script::Refuse(Status::unimplemented("no stream of load records"));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        refused(),
        refused(),
        Script::StreamOpen(vec![Ok(load_of(2, 9))]),
    ]));
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    let calls = |count| tokio::time::timeout(Duration::from_secs(2), engine.wait_calls(count));
    let ended = |what: &'static str| {
        let collector = &collector;
        let url = ranks[0].url();
        async move {
            tokio::time::timeout(Duration::from_secs(5), async {
                while !collector.task_ended(url).await {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
        }
    };
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Loads)
        .await;
    ended("rank 0's stream ends on UNIMPLEMENTED").await;

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Loads)
        .await;
    calls(2)
        .await
        .expect("the rank that joins gets a subscribe call");
    ended("the restarted stream ends on UNIMPLEMENTED").await;
    collector.on_worker_removed(ranks[1].url()).await;
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Loads)
        .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(engine.calls().len(), 2, "a removal, and a second add");

    collector
        .on_worker_added(&ranks[2], SubscriptionKind::Loads)
        .await;
    assert_eq!(records(&reached, 1).await, [Bed::at(&ranks[2], 2, 9)]);
    assert_eq!(engine.calls().len(), 3);
    collector.stop().await;
}

#[tokio::test]
async fn an_add_dropped_while_downgrading_files_nothing() {
    let base = "grpc://shared-between:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let collector = new_collector();
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    for worker in &ranks[1..] {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    let calls = |count| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count));
    calls(1).await.expect("one shared events stream subscribes");

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("the removal semaphore is open");
    let moved = engine.rank_worker(base, 0, 4);
    let add = collector.on_worker_added(&moved, SubscriptionKind::Loads);
    assert!(
        tokio::time::timeout(Duration::from_millis(200), add)
            .await
            .is_err(),
        "the add waits for the old events stream cleanup"
    );
    drop(permits);
    calls(2).await.expect("ranks left downgrade to loads-only");
    assert_eq!(
        reach(&collector, ranks[1].url()).await,
        objects(&ranks[1..]),
        "the dropped add filed nothing"
    );

    collector
        .on_worker_added(&moved, SubscriptionKind::Loads)
        .await;
    assert_eq!(
        reach(&collector, ranks[1].url()).await,
        objects([&moved, &ranks[1], &ranks[2]])
    );
    assert_eq!(
        engine.calls().len(),
        2,
        "it joined the running loads stream"
    );
    collector.stop().await;
}

#[tokio::test]
async fn a_zmq_ranks_removal_neither_restarts_its_sibling_nor_lifts_an_unreachable_veto() {
    let base = "tcp://shared-zmq:9000";
    let engine = FedEngine::default();
    engine.set_cached(&[(0, 10), (1, 11)]);
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks = [engine.zmq_rank(base, 0), engine.zmq_rank(base, 1)];
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    records(&reached, 2).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    let mut filters = engine.filters();
    filters.sort_unstable();
    assert_eq!(filters, [Some(0), Some(1)], "each ZMQ rank is rank-pinned");
    let slot0 = collector.slot_ids(ranks[0].url()).await;
    let slot1 = collector.slot_ids(ranks[1].url()).await;
    assert_ne!(slot0, slot1, "each ZMQ rank has its own slot");

    ranks[0].set_stall(Some(StallReason::Unreachable));
    collector.on_worker_removed(ranks[1].url()).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(engine.calls(), 2, "rank 0's stream did not restart");
    assert_eq!(collector.slot_ids(ranks[0].url()).await, slot0);
    assert_eq!(
        ranks[0].stall_reason(),
        Some(StallReason::Unreachable),
        "no cached observation replayed to clear rank 0's veto"
    );

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Loads)
        .await;
    records(&reached, 3).await;
    let slot1_new = collector.slot_ids(ranks[1].url()).await;
    ranks[1].set_stall(Some(StallReason::Unreachable));
    collector.on_worker_removed(ranks[0].url()).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(engine.calls(), 3, "rank 1's stream did not restart");
    assert_eq!(collector.slot_ids(ranks[1].url()).await, slot1_new);
    assert_eq!(
        ranks[1].stall_reason(),
        Some(StallReason::Unreachable),
        "no cached observation replayed to clear rank 1's veto"
    );
    collector.stop().await;
}

struct DropRosterOnTimeline {
    inner: Arc<dyn Worker>,
    roster: Arc<parking_lot::Mutex<Option<Arc<ArcSwap<EngineRoster>>>>>,
}

impl std::fmt::Debug for DropRosterOnTimeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DropRosterOnTimeline")
            .field("url", &self.inner.url())
            .finish()
    }
}

#[async_trait]
impl Worker for DropRosterOnTimeline {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }
    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        self.inner.runtime_state()
    }
    fn load(&self) -> usize {
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn enable_load_timeline(&self) {
        self.roster.lock().take();
        self.inner.enable_load_timeline();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }
    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }
    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

#[tokio::test]
async fn a_join_whose_task_drops_its_roster_mid_turn_restarts_and_delivers_records() {
    let base = "grpc://shared-exiting:9000";
    let engine = FedEngine::default();
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let rank0 = engine.rank(base, 0);
    let key = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let held_roster = Arc::new(parking_lot::Mutex::new(Some(Arc::new(
        ArcSwap::from_pointee(EngineRoster::from_workers(&[Arc::clone(&rank0)])),
    ))));
    let weak_roster = Arc::downgrade(held_roster.lock().as_ref().unwrap());
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let (exit_tx, exit_rx) = oneshot::channel::<()>();
    let (done_tx, done) = watch::channel(());
    let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
    let (
        slots,
        host,
        sinks,
        registry,
        freed_places,
        stopped,
        avail_lock,
        has_waiting,
        before_lift_turn,
    ) = (
        Arc::clone(&collector.worker_handles),
        Arc::clone(&collector.host),
        Arc::clone(&collector.load_sink),
        Arc::clone(&collector.worker_registry),
        collector.freed_places.clone(),
        Arc::clone(&collector.stopped),
        Arc::clone(&collector.avail_lock),
        Arc::clone(&collector.has_waiting),
        Arc::clone(&collector.before_lift_turn),
    );
    let task_key = key.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "the case drives the stand-in task's lift_turn after roster drop"
    )]
    let handle = tokio::spawn(async move {
        let _ = exit_rx.await;
        let start = Start {
            slots: &slots,
            host: &host,
            load_sink: &sinks,
            registry: &registry,
            freed_places: &freed_places,
            stopped: &stopped,
            avail_lock: &avail_lock,
            has_waiting: &has_waiting,
            before_lift_turn: &before_lift_turn,
        };
        KvEventCollector::<RecordingHost>::lift_turn(
            &start,
            &task_key,
            id,
            false,
            &OnceLock::new(),
            None,
        )
        .await;
        drop(done_tx);
    });
    {
        let mut handles = collector.worker_handles.lock().await;
        handles.join(&key, &rank0, "m".to_string(), SubscriptionKind::Loads);
        handles.insert(
            key.clone(),
            Slot::Active(WorkerSubscription {
                id,
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                worker_url: rank0.url().to_string(),
                roster: weak_roster,
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: false,
                streamless: false,
            }),
        );
    }

    let rank1: Arc<dyn Worker> = Arc::new(DropRosterOnTimeline {
        inner: engine.rank(base, 1),
        roster: Arc::clone(&held_roster),
    });
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    {
        let add = collector.on_worker_added(&rank1, SubscriptionKind::Loads);
        let mut add = std::pin::pin!(add);
        assert!(
            std::future::Future::poll(add.as_mut(), &mut cx).is_ready(),
            "a live-roster join finishes inline without waiting after join"
        );
    }
    let _ = exit_tx.send(());
    wait_until(
        "the exiting task restarts the stream for the joined rank",
        || engine.open() == 1,
    )
    .await;
    engine.send(1, 77);
    assert_eq!(records(&reached, 1).await, [Bed::at(&rank1, 1, 77)]);
    collector.stop().await;
}

#[traced_test]
#[tokio::test]
async fn a_mid_join_retirement_reaps_an_aborted_task_and_restarts_the_stream() {
    let base = "grpc://shared-reap:9000";
    let engine = FedEngine::default();
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let rank0 = engine.rank(base, 0);
    let key = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let held_roster = Arc::new(parking_lot::Mutex::new(Some(Arc::new(
        ArcSwap::from_pointee(EngineRoster::from_workers(&[Arc::clone(&rank0)])),
    ))));
    let weak_roster = Arc::downgrade(held_roster.lock().as_ref().unwrap());
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let (panic_tx, panic_rx) = oneshot::channel::<()>();
    let (done_tx, done) = watch::channel(());
    #[expect(
        clippy::disallowed_methods,
        reason = "stand-in task panics before lift_turn to test fallback reap"
    )]
    let handle = tokio::spawn(async move {
        let _hold = done_tx;
        let _ = panic_rx.await;
        panic!("simulated task panic before lift_turn");
    });
    {
        let mut handles = collector.worker_handles.lock().await;
        handles.join(&key, &rank0, "m".to_string(), SubscriptionKind::Loads);
        handles.insert(
            key.clone(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                worker_url: rank0.url().to_string(),
                roster: weak_roster,
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: false,
                streamless: false,
            }),
        );
    }

    let rank1: Arc<dyn Worker> = Arc::new(DropRosterOnTimeline {
        inner: engine.rank(base, 1),
        roster: Arc::clone(&held_roster),
    });
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    {
        let add = collector.on_worker_added(&rank1, SubscriptionKind::Loads);
        let mut add = std::pin::pin!(add);
        assert!(
            std::future::Future::poll(add.as_mut(), &mut cx).is_ready(),
            "mid-join retirement finishes inline without suspending the add"
        );
    }
    let _ = panic_tx.send(());
    wait_until(
        "the cleanup task lifts the reservation and restarts the stream",
        || engine.open() == 1,
    )
    .await;
    assert!(
        logs_contain("KV event subscription task failed"),
        "the cleanup task reports the retired task's JoinError"
    );
    engine.send(1, 88);
    assert_eq!(records(&reached, 1).await, [Bed::at(&rank1, 1, 88)]);
    collector.stop().await;
}

#[tokio::test]
async fn a_cancelled_same_slot_add_behind_an_exiting_task_files_nothing() {
    let base = "grpc://shared-exiting-open:9000";
    let engine = FedEngine::default();
    let collector = new_collector();
    let rank0 = engine.rank(base, 0);
    let key = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let (_done_tx, done) = watch::channel(());
    #[expect(
        clippy::disallowed_methods,
        reason = "stand-in task held open while cancelled adds wait on done"
    )]
    let handle = tokio::spawn(async move {
        let _ = shutdown_rx.await;
    });
    {
        let mut handles = collector.worker_handles.lock().await;
        handles.join(&key, &rank0, "m".to_string(), SubscriptionKind::Loads);
        handles.insert(
            key.clone(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                worker_url: rank0.url().to_string(),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: false,
                streamless: false,
            }),
        );
    }
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    for ended in [false, true] {
        if let Some(Slot::Active(sub)) = collector.worker_handles.lock().await.get_mut(&key) {
            sub.ended = ended;
        }
        let rank2 = engine.rank(base, 2);
        {
            let add = collector.on_worker_added(&rank2, SubscriptionKind::Loads);
            let mut add = std::pin::pin!(add);
            assert!(
                std::future::Future::poll(add.as_mut(), &mut cx).is_pending(),
                "ended={ended}: add waits for done before filing"
            );
        }
        assert_eq!(
            collector.slot_ids(rank2.url()).await,
            (None, None),
            "ended={ended}: cancelled add filed nothing"
        );
    }
    collector.stop().await;
}

#[traced_test]
#[tokio::test]
async fn an_add_behind_an_unfinished_handle_retries_and_logs_its_join_error() {
    let base = "grpc://shared-joinerr:9000";
    let engine = FedEngine::default();
    let collector = new_collector();
    let rank0 = engine.rank(base, 0);
    let key = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let (done_tx, done) = watch::channel(());
    let (panic_tx, panic_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "stand-in task exits with a JoinError after done has already closed"
    )]
    let handle = tokio::spawn(async move {
        let _ = panic_rx.await;
        panic!("simulated escaped task panic");
    });
    {
        let mut handles = collector.worker_handles.lock().await;
        handles.join(&key, &rank0, "m".to_string(), SubscriptionKind::Loads);
        handles.insert(
            key.clone(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                worker_url: rank0.url().to_string(),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: false,
                streamless: false,
            }),
        );
    }

    let rank1 = engine.rank(base, 1);
    *collector.after_done_open.lock() = Some(Box::new(move || drop(done_tx)));
    let mut add = std::pin::pin!(collector.on_worker_added(&rank1, SubscriptionKind::Loads));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut add)
            .await
            .is_err(),
        "add retries before filing when done closes while the old handle is pending"
    );
    assert!(
        collector.after_done_open.lock().is_none(),
        "the hook fired right after the open done check"
    );
    {
        let handles = collector
            .worker_handles
            .try_lock()
            .expect("slot lock must not be held while retrying");
        assert_eq!(
            KvEventCollector::<RecordingHost>::ids_under(&handles, rank1.url()),
            (None, None),
            "membership is not committed while the old handle is pending"
        );
    }

    let _ = panic_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), add)
        .await
        .expect("add completes once the panicking task finishes");
    assert!(
        logs_contain("KV event subscription task failed"),
        "the pending handle's eventual JoinError is preserved and logged"
    );
    wait_until("a new stream opens after the failed task is reaped", || {
        engine.open() == 1
    })
    .await;
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rank_joining_panicking_shared_stream_starts_a_new_stream_and_retires_stalls() {
    use std::sync::mpsc as std_mpsc;

    #[derive(Clone, Debug)]
    struct PanicFirstEngine {
        inner: FedEngine,
        panic_next: Arc<AtomicBool>,
        connects: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl EngineConnector for PanicFirstEngine {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            self.connects.fetch_add(1, Ordering::SeqCst);
            assert!(
                !self.panic_next.swap(false, Ordering::SeqCst),
                "simulated shared load stream panic"
            );
            Ok(Arc::new(self.inner.clone()))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Ok(Arc::new(self.inner.clone()))
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let base = "grpc://shared-panic-join.invalid:9000";
    let inner = FedEngine::default();
    let connects = Arc::new(AtomicUsize::new(0));
    let connector = Arc::new(PanicFirstEngine {
        inner: inner.clone(),
        panic_next: Arc::new(AtomicBool::new(true)),
        connects: Arc::clone(&connects),
    });
    let make_rank = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .dp_config(rank, 2)
                .build(),
        )
    };

    let collector = new_collector();
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);
    let rank0 = make_rank(0);
    let rank1 = make_rank(1);
    registry.register(Arc::clone(&rank0)).expect("registered");
    registry.register(Arc::clone(&rank1)).expect("registered");

    let rt0 = rank0.runtime_state().expect("runtime");
    let rt1 = rank1.runtime_state().expect("runtime");
    for (w, rt) in [(&rank0, &rt0), (&rank1, &rt1)] {
        liveness::on_load_report(
            w,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
    }

    let (locked_tx, locked_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let lock_rt = Arc::clone(&rt0);
    let lock_thread = std::thread::spawn(move || {
        let _guard = lock_rt.liveness_lock();
        let _ = locked_tx.send(());
        let _ = release_rx.recv_timeout(Duration::from_secs(5));
    });
    locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("liveness lock acquired");

    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    wait_until(
        "lift_turn acquired the slot lock while retiring rt0",
        || collector.worker_handles.try_lock().is_err(),
    )
    .await;
    assert_eq!(connects.load(Ordering::SeqCst), 1);

    let mut add = std::pin::pin!(collector.on_worker_added(&rank1, SubscriptionKind::Loads));
    let pending = futures::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(add.as_mut(), cx).is_pending())
    })
    .await;
    let _ = release_tx.send(());
    lock_thread.join().expect("lock thread finished");
    assert!(
        pending,
        "a rank must wait while lift_turn retires a panicked shared stream"
    );
    tokio::time::timeout(Duration::from_secs(5), add)
        .await
        .expect("rank1 add completes once panic lifts");
    wait_until("a fresh shared stream opens for rank1", || {
        inner.open() == 1
    })
    .await;
    assert_eq!(connects.load(Ordering::SeqCst), 2);
    assert_eq!(rank0.stall_reason(), None);
    assert!(!rt0.engine_stalled());
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn panicking_shared_stream_retires_every_joined_rank() {
    #[derive(Clone, Debug)]
    struct SignaledPanicEngine {
        entered: Arc<AtomicBool>,
        panic_now: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl EngineConnector for SignaledPanicEngine {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            self.entered.store(true, Ordering::Release);
            self.panic_now.notified().await;
            panic!("simulated multi-rank shared load stream panic");
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let base = "grpc://shared-panic-all.invalid:9000";
    let entered = Arc::new(AtomicBool::new(false));
    let panic_now = Arc::new(tokio::sync::Notify::new());
    let connector = Arc::new(SignaledPanicEngine {
        entered: Arc::clone(&entered),
        panic_now: Arc::clone(&panic_now),
    });
    let make_rank = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .dp_config(rank, 2)
                .build(),
        )
    };

    let collector = new_collector();
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);
    let rank0 = make_rank(0);
    let rank1 = make_rank(1);
    registry.register(Arc::clone(&rank0)).expect("registered");
    registry.register(Arc::clone(&rank1)).expect("registered");

    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    wait_until("shared stream entered connect", || {
        entered.load(Ordering::Acquire)
    })
    .await;
    collector
        .on_worker_added(&rank1, SubscriptionKind::Loads)
        .await;

    let rt0 = rank0.runtime_state().expect("runtime");
    let rt1 = rank1.runtime_state().expect("runtime");
    for (w, rt) in [(&rank0, &rt0), (&rank1, &rt1)] {
        liveness::on_load_report(
            w,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
    }

    panic_now.notify_one();
    for _ in 0..200 {
        if collector.task_ended(rank0.url()).await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(collector.task_ended(rank0.url()).await);
    assert_eq!(rank0.stall_reason(), None);
    assert!(!rt0.engine_stalled());
    assert_eq!(rank1.stall_reason(), None);
    assert!(!rt1.engine_stalled());
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mid_join_panic_reservation_retires_stalls_before_respawning() {
    #[derive(Clone, Debug)]
    struct MidJoinPanicEngine {
        inner: FedEngine,
        entered: Arc<AtomicBool>,
        panic_now: Arc<tokio::sync::Notify>,
        panic_next: Arc<AtomicBool>,
        connects: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl EngineConnector for MidJoinPanicEngine {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            self.connects.fetch_add(1, Ordering::SeqCst);
            if self.panic_next.swap(false, Ordering::SeqCst) {
                self.entered.store(true, Ordering::Release);
                self.panic_now.notified().await;
                panic!("simulated mid-join shared load stream panic");
            }
            Ok(Arc::new(self.inner.clone()))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Ok(Arc::new(self.inner.clone()))
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let base = "grpc://shared-mid-join-panic.invalid:9000";
    let inner = FedEngine::default();
    let entered = Arc::new(AtomicBool::new(false));
    let panic_now = Arc::new(tokio::sync::Notify::new());
    let connects = Arc::new(AtomicUsize::new(0));
    let connector = Arc::new(MidJoinPanicEngine {
        inner: inner.clone(),
        entered: Arc::clone(&entered),
        panic_now: Arc::clone(&panic_now),
        panic_next: Arc::new(AtomicBool::new(true)),
        connects: Arc::clone(&connects),
    });
    let make_rank = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .dp_config(rank, 2)
                .build(),
        )
    };

    let collector = new_collector();
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);
    let rank0 = make_rank(0);
    let rank1 = make_rank(1);
    registry.register(Arc::clone(&rank0)).expect("registered");
    registry.register(Arc::clone(&rank1)).expect("registered");

    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    wait_until("first connect entered", || entered.load(Ordering::Acquire)).await;

    let rt0 = rank0.runtime_state().expect("runtime");
    liveness::on_load_report(
        &rank0,
        Some(rt0.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    assert!(rt0.engine_stalled());

    let key = KvEventCollector::<RecordingHost>::slot_key(&rank0);
    let roster_weak = match collector.worker_handles.lock().await.get(key) {
        Some(Slot::Active(sub)) => sub.roster.clone(),
        _ => panic!("expected active shared slot for rank0"),
    };
    let hook_notify = Arc::clone(&panic_now);
    *collector.before_roster_count.lock() = Some(Box::new(move || {
        hook_notify.notify_one();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && roster_weak.strong_count() > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            roster_weak.strong_count(),
            1,
            "panicking reader should drop its roster before strong_count check"
        );
    }));

    collector
        .on_worker_added(&rank1, SubscriptionKind::Loads)
        .await;
    assert!(
        collector.before_roster_count.lock().is_none(),
        "before_roster_count hook should fire during rank1 join"
    );

    wait_until(
        "a fresh shared stream opens after mid-join panic reservation lifts",
        || inner.open() == 1,
    )
    .await;
    assert_eq!(connects.load(Ordering::SeqCst), 2);
    assert_eq!(
        rank0.stall_reason(),
        None,
        "mid-join panic reservation must retire rank0's idle engine wedge before respawning"
    );
    assert!(
        !rt0.engine_stalled(),
        "mid-join panic reservation must clear rank0's engine_stalled before respawning"
    );
    collector.stop().await;
}

async fn seed_shared_slot<H: KvEventHost>(
    collector: &KvEventCollector<H>,
    key: &str,
    members: &[(&Arc<dyn Worker>, SubscriptionKind)],
) {
    let mut handles = collector.worker_handles.lock().await;
    for (worker, kind) in members {
        handles.join(key, worker, UNKNOWN_MODEL_ID.to_string(), *kind);
    }
    KvEventCollector::spawn_slot_task(&mut handles, &collector.start(), key);
}

#[tokio::test]
async fn a_non_carrier_events_removal_runs_under_permits_while_sibling_records_land() {
    let base = "grpc://shared-permits:9000";
    let engine = FedEngine::default();
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks: Vec<_> = (0..3).map(|rank| engine.rank(base, rank)).collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
            (&ranks[2], SubscriptionKind::Events),
        ],
    )
    .await;
    wait_until("shared events stream opens", || engine.open() == 1).await;
    let slot_before = collector.slot_ids(ranks[0].url()).await;
    for worker in &ranks {
        assert!(worker
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed));
    }

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("semaphore open");
    let mut removal = std::pin::pin!(collector.on_worker_removed(ranks[1].url()));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut removal)
            .await
            .is_err(),
        "non-carrier removal waits on SINK_REMOVAL_PERMITS"
    );

    engine.send(2, 42);
    assert_eq!(records(&reached, 1).await, [Bed::at(&ranks[2], 2, 42)]);
    assert_eq!(collector.slot_ids(ranks[0].url()).await, slot_before);
    assert_eq!(engine.calls(), 1);

    let re_added = engine.rank(base, 1);
    {
        let add = collector.on_worker_added(&re_added, SubscriptionKind::Events);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), add)
                .await
                .is_err(),
            "re-add waits for rank 1's remove_member cleanup"
        );
    }
    assert_eq!(
        reach(&collector, ranks[0].url()).await,
        objects([&ranks[0], &ranks[2]])
    );

    drop(permits);
    tokio::time::timeout(Duration::from_secs(5), removal)
        .await
        .expect("removal completes once a permit frees");
    assert!(host
        .calls()
        .contains(&format!("remove_member {base} {}", ranks[1].url())));
    assert!(!ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    assert!(ranks[0]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    collector.stop().await;
}

#[tokio::test]
async fn a_non_carrier_member_removal_wakes_waiting_worker_and_blocks_stop() {
    let base = "grpc://shared-wake:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost {
        loads_only_open: true,
        ..RecordingHost::default()
    });
    host.remove_count.store(1, Ordering::Relaxed);
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
            (&ranks[2], SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribes");

    let mut freed_rx = collector.freed_places.subscribe();
    collector.on_worker_removed(ranks[1].url()).await;
    let (model, _) = tokio::time::timeout(Duration::from_secs(2), freed_rx.recv())
        .await
        .expect("non-carrier removal publishes freed place")
        .expect("channel open");
    assert_eq!(&*model, UNKNOWN_MODEL_ID);

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((entered_tx, release_rx));
    {
        let rem = collector.on_worker_removed(ranks[2].url());
        tokio::select! {
            () = rem => panic!("remove_member_count gate did not hold"),
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("non-carrier cleanup entered remove_member_count")
                    .expect("gate sender alive");
            }
        }
    }
    let mut stop = std::pin::pin!(collector.stop());
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            () = &mut stop => panic!("stop returned before non-carrier cleanup finished"),
            () = async {
                while Arc::strong_count(&ranks[0]) > 1 {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            } => {}
        }
    })
    .await
    .expect("carrier exited while non-carrier cleanup stayed blocked");
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut stop)
            .await
            .is_err(),
        "stop waits for in-flight non-carrier leaving cleanup after carrier exits"
    );
    release_tx.send(()).expect("release cleanup");
    tokio::time::timeout(Duration::from_secs(5), stop)
        .await
        .expect("stop finishes once leaving cleanup completes");
}

#[tokio::test]
async fn a_shared_events_stream_propagates_unavailable_to_events_members_only() {
    let base = "grpc://shared-unavail:9000";
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Refuse(Status::unimplemented("no kv events"))),
        loads: Box::new(Script::Open),
    });
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&ranks[2], SubscriptionKind::Loads)
        .await;

    let is_unavail = |w: &Arc<dyn Worker>| {
        w.runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.unavailable)
    };
    wait_until("unavailable propagates to both events members", || {
        is_unavail(&ranks[0]) && is_unavail(&ranks[1])
    })
    .await;
    assert!(!is_unavail(&ranks[2]));

    let late = engine.rank_worker(base, 3, 4);
    collector
        .on_worker_added(&late, SubscriptionKind::Events)
        .await;
    assert!(is_unavail(&late));
    assert!(late
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));

    collector.on_worker_removed(ranks[1].url()).await;
    assert!(!ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed || t.unavailable));
    assert!(is_unavail(&ranks[0]));
    collector.stop().await;
}

#[tokio::test]
async fn an_ended_events_slot_retires_when_last_events_rank_leaves_beside_loads() {
    let base = "grpc://shared-ended-ev:9000";
    let engine = ScriptedEngine::new(Script::Refuse(Status::unimplemented("no stream")));
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !collector.task_ended(ranks[0].url()).await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("ended on UNIMPLEMENTED");
    assert!(!host.calls().iter().any(|c| c.starts_with("model_left")));

    collector.on_worker_removed(ranks[0].url()).await;
    assert!(
        host.calls()
            .contains(&format!("model_left {UNKNOWN_MODEL_ID}")),
        "model_left fired even with Loads sibling remaining: {:?}",
        host.calls()
    );
    collector.stop().await;
}

#[tokio::test]
async fn a_departing_events_member_clears_shared_runtime_without_live_arc_or_caller() {
    let base = "grpc://shared-stale-rt:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let collector = new_collector();
    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    let rank1_url = rank1.url().to_string();
    let shared_rt = rank1.runtime_state().expect("runtime");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&rank1, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribes");
    shared_rt.set_kv_events_unavailable(true);

    drop(rank1);
    collector.on_worker_removed(&rank1_url).await;
    let totals = shared_rt.kv_event_totals().expect("totals");
    assert!(!totals.events_subscribed && !totals.unavailable);

    let rank1_again = engine.rank_worker(base, 1, 4);
    assert!(rank1_again.inherit_shared_state_from(&*engine.rank_worker(base, 1, 4)));
    let rank1_rt = rank1_again.runtime_state().expect("runtime");
    collector
        .on_worker_added(&rank1_again, SubscriptionKind::Events)
        .await;
    assert!(rank1_rt
        .kv_event_totals()
        .is_some_and(|t| t.events_subscribed));

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("semaphore open");
    let mut r0_rem = std::pin::pin!(collector.on_worker_removed(rank0.url()));
    assert!(tokio::time::timeout(Duration::from_millis(50), &mut r0_rem)
        .await
        .is_err());
    {
        let mut r1_rem = std::pin::pin!(collector.on_worker_removed(rank1_again.url()));
        assert!(tokio::time::timeout(Duration::from_millis(50), &mut r1_rem)
            .await
            .is_err());
    }
    drop(rank1_again);
    drop(permits);
    tokio::time::timeout(Duration::from_secs(5), r0_rem)
        .await
        .expect("carrier removal finishes");
    assert!(
        !rank1_rt
            .kv_event_totals()
            .is_some_and(|t| t.events_subscribed || t.unavailable),
        "cancelled non-carrier removal cleared flags when reservation lifted"
    );
    collector.stop().await;
}

#[tokio::test]
async fn carrier_removal_defers_model_left_while_sibling_events_member_remains() {
    let base = "grpc://shared-handoff:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribes");

    collector.on_worker_removed(ranks[0].url()).await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("sibling takes over as carrier");
    assert!(
        !host.calls().iter().any(|c| c.starts_with("model_left")),
        "model_left deferred while sibling events member remains: {:?}",
        host.calls()
    );

    collector.on_worker_removed(ranks[1].url()).await;
    assert!(host
        .calls()
        .contains(&format!("model_left {UNKNOWN_MODEL_ID}")));
    collector.stop().await;
}

#[test]
fn a_departing_non_carrier_lift_recreates_no_series_after_upkeep() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL_BASE: &str = "grpc://departing-late-write:9000";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let host = Arc::new(RecordingHost {
                loads_only_open: true,
                ..RecordingHost::default()
            });
            let collector = KvEventCollector::new(host);
            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank1_url = rank1.url().to_string();
            let rank1_rt = rank1.runtime_state().expect("runtime");
            let listed = || {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{rank1_url}\"")))
            };
            seed_shared_slot(
                &collector,
                URL_BASE,
                &[
                    (&rank0, SubscriptionKind::Events),
                    (&rank1, SubscriptionKind::Events),
                ],
            )
            .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");
            assert!(listed(), "departing rank publishes its series");

            let mut handles = collector.worker_handles.lock().await;
            let start = collector.start();
            let r0_left = handles
                .leave(URL_BASE, rank0.url())
                .map(|m| (rank0.url(), m));
            let Settled::Stop(sub) =
                KvEventCollector::settle(&mut handles, &start, URL_BASE, r0_left)
            else {
                panic!("carrier leave reserves slot");
            };
            let _ = sub.shutdown_tx.send(());
            let r1_left = handles
                .leave(URL_BASE, &rank1_url)
                .map(|m| (rank1_url.as_str(), m));
            assert!(matches!(
                KvEventCollector::settle(&mut handles, &start, URL_BASE, r1_left),
                Settled::Leaving(_)
            ));
            Metrics::remove_worker_metrics(&rank1_url, Arc::downgrade(&rank1));
            let witness = Arc::downgrade(&rank1);
            drop(rank1);

            series.run_upkeep();
            assert!(
                series.is_retired(&rank1_url),
                "reservation retains departing rank through carrier cleanup"
            );
            assert!(!listed());

            drop(handles);
            tokio::time::timeout(Duration::from_secs(5), sub.handle)
                .await
                .expect("carrier task finishes")
                .expect("carrier task exits cleanly");
            assert_eq!(witness.strong_count(), 0, "lift released retained roster");
            assert!(!listed(), "departing member lift recreated no series");
            series.run_upkeep();
            assert!(!series.is_retired(&rank1_url));
            assert!(!rank1_rt
                .kv_event_totals()
                .is_some_and(|t| t.events_subscribed || t.unavailable));
            collector.stop().await;
        });
    });
}

#[tokio::test]
async fn a_panicking_non_carrier_member_cleanup_still_publishes_a_freed_place() {
    let base = "grpc://shared-panic-wake:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    host.panic_on_remove.store(true, Ordering::Relaxed);
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribes");

    let mut freed_rx = collector.freed_places.subscribe();
    collector.on_worker_removed(ranks[1].url()).await;
    let (model, _) = tokio::time::timeout(Duration::from_millis(500), freed_rx.recv())
        .await
        .expect("panicking non-carrier removal still publishes a freed place")
        .expect("channel open");
    assert_eq!(&*model, UNKNOWN_MODEL_ID);
    assert!(!ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    collector.stop().await;
}

#[tokio::test]
async fn carrier_handoff_preserves_unavailable_until_successor_connects() {
    let base = "grpc://shared-handoff-unavail:9000";
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("relay down")),
        Script::Open,
        Script::Refuse(Status::unavailable("successor not ready")),
        Script::Open,
    ]));
    let collector = new_collector();
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
        ],
    )
    .await;
    let is_unavail = |w: &Arc<dyn Worker>| {
        w.runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.unavailable)
    };
    wait_until("unavailable propagates to both events members", || {
        is_unavail(&ranks[0]) && is_unavail(&ranks[1])
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("carrier entered loads fallback");

    collector.on_worker_removed(ranks[0].url()).await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(3))
        .await
        .expect("successor started subscribing");
    assert!(
        is_unavail(&ranks[1]),
        "unavailable survives carrier handoff until successor connects"
    );
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(4))
        .await
        .expect("successor connected");
    wait_until("unavailable clears once successor connects", || {
        !is_unavail(&ranks[1])
    })
    .await;
    collector.stop().await;
}

#[test]
fn a_stale_roster_snapshot_cannot_raise_unavailable_for_a_departed_member() {
    struct NotifyOnWarn(parking_lot::Mutex<Option<sync_mpsc::Sender<()>>>);
    impl tracing::Subscriber for NotifyOnWarn {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() == tracing::Level::WARN
                && metadata.target().ends_with("kv_events::subscription")
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if self.enabled(event.metadata()) {
                if let Some(tx) = self.0.lock().take() {
                    let _ = tx.send(());
                }
            }
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    let base = "grpc://shared-stale-roster:9000";
    let engine = ScriptedEngine::new(Script::Refuse(Status::unimplemented("no kv events")));
    let collector = Arc::new(new_collector());
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    let is_unavail = |w: &Arc<dyn Worker>| {
        w.runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.unavailable)
    };
    let (reached_tx, reached_rx) = sync_mpsc::channel();
    let (ready_tx, ready_rx) = sync_mpsc::channel();
    let avail_guard = collector.avail_lock.lock();

    let runner = std::thread::spawn({
        let collector = Arc::clone(&collector);
        let ranks = ranks.clone();
        move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let subscriber = NotifyOnWarn(parking_lot::Mutex::new(Some(reached_tx)));
            tracing::subscriber::with_default(subscriber, || {
                rt.block_on(async {
                    let (roster, mut done) = {
                        let mut handles = collector.worker_handles.lock().await;
                        handles.join(
                            base,
                            &ranks[0],
                            UNKNOWN_MODEL_ID.to_string(),
                            SubscriptionKind::Events,
                        );
                        handles.join(
                            base,
                            &ranks[1],
                            UNKNOWN_MODEL_ID.to_string(),
                            SubscriptionKind::Events,
                        );
                        KvEventCollector::spawn_slot_task(&mut handles, &collector.start(), base);
                        let Some(Slot::Active(sub)) = handles.get(base) else {
                            panic!("active slot");
                        };
                        (sub.roster.upgrade().expect("live roster"), sub.done.clone())
                    };
                    let _ = ready_tx.send((roster, Handle::current()));
                    let _ = done.changed().await;
                    collector.stop().await;
                });
            });
        }
    });

    let (roster, rt_handle) = ready_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("seeded");
    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer observed terminal refusal and entered set_unavailable");
    let (pong_tx, pong_rx) = sync_mpsc::channel();
    rt_handle.spawn(async move {
        let _ = pong_tx.send(());
    });
    assert!(
        pong_rx.recv_timeout(Duration::from_millis(20)).is_err(),
        "writer thread must block on avail_lock before yielding"
    );
    assert!(
        !is_unavail(&ranks[0]) && !is_unavail(&ranks[1]),
        "set_unavailable must serialize with avail_lock"
    );
    roster.store(Arc::new(EngineRoster::from_workers(std::iter::once(
        &ranks[0],
    ))));
    drop(avail_guard);
    runner.join().expect("writer task completed");
    assert!(is_unavail(&ranks[0]), "carrier marked unavailable");
    assert!(
        !is_unavail(&ranks[1]),
        "stale roster snapshot must not raise unavailable on departed member"
    );
}

#[test]
fn replacing_an_unavailable_non_carrier_with_non_streaming_resets_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL_BASE: &str = "grpc://replace-unavail-gauge:9000";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Sequence(vec![
                Script::Refuse(Status::failed_precondition("relay down")),
                Script::Open,
            ]));
            let collector = new_collector();
            let reached = Arc::new(Reached::default());
            collector.set_load_sink(&reached);
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank1_url = rank1.url().to_string();
            let rank1_rt = rank1.runtime_state().expect("runtime");
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");

            let gauge = || -> Option<f64> {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                let prefix = format!("smg_kv_events_unavailable{{worker=\"{rank1_url}\"}}");
                rendered
                    .lines()
                    .find(|line| line.starts_with(&prefix))
                    .and_then(|line| line.rsplit(' ').next()?.parse().ok())
            };

            seed_shared_slot(
                &collector,
                URL_BASE,
                &[
                    (&rank0, SubscriptionKind::Events),
                    (&rank1, SubscriptionKind::Events),
                ],
            )
            .await;
            wait_until("non-carrier gauge raised to 1", || gauge() == Some(1.0)).await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
                .await
                .expect("carrier entered loads fallback");

            let http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&rank1_url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&http));
            let witness = Arc::downgrade(&rank1);
            drop(rank1);
            assert!(
                witness.strong_count() > 0,
                "roster still holds replaced rank"
            );

            collector.on_worker_added_without_stream(&http).await;
            assert_eq!(witness.strong_count(), 0, "roster swap dropped old handle");
            assert_eq!(
                gauge(),
                Some(0.0),
                "non-streaming replacement must reset preserved unavailable gauge"
            );
            assert!(!rank1_rt
                .kv_event_totals()
                .is_some_and(|t| t.events_subscribed || t.unavailable));
            collector.stop().await;
        });
    });
}

#[tokio::test]
async fn carrier_removal_during_sink_cleanup_preserves_observed_relay_failure() {
    struct GatedSink {
        gate: parking_lot::Mutex<Option<RemoveGate>>,
    }
    impl KvEventSink for GatedSink {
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
        fn removed_count(&self, (): ()) -> usize {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            0
        }
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }
    struct GatedSinkHost {
        sink: Arc<GatedSink>,
    }
    impl KvEventHost for GatedSinkHost {
        type Sink = GatedSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<GatedSink>> {
            Some((Arc::clone(&self.sink), ()))
        }
        fn model_left(&self, _: &str) {}
    }

    let base = "grpc://shared-cleanup-handoff:9000";
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("relay down")),
        Script::Refuse(Status::unavailable("successor not ready")),
        Script::Open,
    ]));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let host = Arc::new(GatedSinkHost {
        sink: Arc::new(GatedSink {
            gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
        }),
    });
    let collector = Arc::new(KvEventCollector::new(host));
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
        ],
    )
    .await;

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("carrier reached sink removal after relay failure")
        .expect("gate sender alive");

    #[expect(clippy::disallowed_methods, reason = "test drives concurrent removal")]
    let remove = tokio::spawn({
        let collector = Arc::clone(&collector);
        let url = ranks[0].url().to_string();
        async move { collector.on_worker_removed(&url).await }
    });
    wait_until("carrier removal reserved slot", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| matches!(h.get(base), Some(Slot::Removing(_))))
    })
    .await;

    release_tx.send(()).expect("release sink cleanup");
    tokio::time::timeout(Duration::from_secs(5), remove)
        .await
        .expect("carrier removal finishes")
        .expect("removal task joins");

    let is_unavail = |w: &Arc<dyn Worker>| {
        w.runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.unavailable)
    };
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("successor attempted subscribe");
    assert!(
        is_unavail(&ranks[1]),
        "relay failure observed before sink cleanup must survive carrier removal"
    );
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(3))
        .await
        .expect("successor connected");
    wait_until("unavailable clears once successor connects", || {
        !is_unavail(&ranks[1])
    })
    .await;
    collector.stop().await;
}

#[test]
fn a_cancelled_non_carrier_removal_retains_worker_through_sink_purge() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    struct PurgeHost {
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
    }
    impl KvEventHost for PurgeHost {
        type Sink = NullSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            Some((Arc::new(NullSink), ()))
        }
        fn remove_member_count(&self, _: &str, worker_url: &str) -> usize {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            metrics::with_local_recorder(&*self.recorder, || {
                metrics::gauge!("smg_kv_index_blocks", "worker" => worker_url.to_owned()).set(0.0);
                metrics::gauge!(
                    "smg_kv_event_degraded_ranks",
                    "worker" => worker_url.to_owned()
                )
                .set(0.0);
            });
            1
        }
        fn model_left(&self, _: &str) {}
    }

    const URL_BASE: &str = "grpc://cancelled-purge-retain:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let host = Arc::new(PurgeHost {
                gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
                recorder: Arc::clone(&recorder),
            });
            let collector = KvEventCollector::new(host);
            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank1_url = rank1.url().to_string();
            let listed = || {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{rank1_url}\"")))
            };

            seed_shared_slot(
                &collector,
                URL_BASE,
                &[
                    (&rank0, SubscriptionKind::Events),
                    (&rank1, SubscriptionKind::Events),
                ],
            )
            .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");
            assert!(listed(), "departing rank publishes its series");

            let witness = Arc::downgrade(&rank1);
            Metrics::remove_worker_metrics(&rank1_url, Arc::downgrade(&rank1));
            drop(rank1);
            assert!(
                witness.strong_count() > 0,
                "roster holds departing rank until leave turn"
            );

            {
                let mut removal = std::pin::pin!(collector.on_worker_removed(&rank1_url));
                tokio::select! {
                    () = &mut removal => panic!("removal must block while purge is gated"),
                    res = entered_rx => res.expect("purge reached gate"),
                }
            }

            series.run_upkeep();
            assert!(
                series.is_retired(&rank1_url),
                "cleanup task must retain departing worker through sink purge"
            );

            release_tx.send(()).expect("release purge gate");
            wait_until("cleanup task finishes and releases worker", || {
                witness.strong_count() == 0
            })
            .await;
            assert!(
                !listed(),
                "sink purge must not recreate retired series for removed rank"
            );
            series.run_upkeep();
            assert!(!series.is_retired(&rank1_url));
            collector.stop().await;
        });
    });
}

#[test]
fn a_retired_and_reused_url_is_not_marked_unavailable_by_old_shared_stream() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL_BASE: &str = "grpc://retire-reuse-unavail:9000";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Sequence(vec![
                Script::Refuse(Status::failed_precondition("relay down")),
                Script::Open,
            ]));
            let collector = new_collector();
            let reached = Arc::new(Reached::default());
            collector.set_load_sink(&reached);
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank1_url = rank1.url().to_string();
            let rank1_rt = rank1.runtime_state().expect("runtime");
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");

            let gauge = || -> Option<f64> {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                let prefix = format!("smg_kv_events_unavailable{{worker=\"{rank1_url}\"}}");
                rendered
                    .lines()
                    .find(|line| line.starts_with(&prefix))
                    .and_then(|line| line.rsplit(' ').next()?.parse().ok())
            };

            seed_shared_slot(
                &collector,
                URL_BASE,
                &[
                    (&rank0, SubscriptionKind::Events),
                    (&rank1, SubscriptionKind::Events),
                ],
            )
            .await;

            // Remove and re-register the same URL before the old roster is pruned.
            registry.remove_by_url(&rank1_url);
            let successor: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&rank1_url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .health_config(no_health_check())
                    .build(),
            );
            registry
                .register(Arc::clone(&successor))
                .expect("register successor at reused URL");

            wait_until("old stream marked carrier unavailable", || {
                rank0
                    .runtime_state()
                    .and_then(|s| s.kv_event_totals())
                    .is_some_and(|t| t.unavailable)
            })
            .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
                .await
                .expect("carrier entered loads fallback");

            collector.on_worker_added_without_stream(&successor).await;
            assert_ne!(
                gauge(),
                Some(1.0),
                "old shared stream must not raise reused URL's unavailable gauge"
            );
            assert!(
                gauge().is_none(),
                "retired member's detached gauge must not create a series for reused URL"
            );
            assert!(!rank1_rt
                .kv_event_totals()
                .is_some_and(|t| t.events_subscribed || t.unavailable));
            collector.stop().await;
        });
    });
}

#[test]
fn an_earlier_roster_rebuild_retains_unregistered_sibling_through_sink_purge() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    struct PurgeHost {
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
    }
    impl KvEventHost for PurgeHost {
        type Sink = NullSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            Some((Arc::new(NullSink), ()))
        }
        fn remove_member_count(&self, _: &str, worker_url: &str) -> usize {
            metrics::with_local_recorder(&*self.recorder, || {
                metrics::gauge!("smg_kv_index_blocks", "worker" => worker_url.to_owned()).set(0.0);
                metrics::gauge!(
                    "smg_kv_event_degraded_ranks",
                    "worker" => worker_url.to_owned()
                )
                .set(0.0);
            });
            1
        }
        fn model_left(&self, _: &str) {}
    }

    const URL_BASE: &str = "grpc://rebuild-retain-purge:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let host = Arc::new(PurgeHost {
                recorder: Arc::clone(&recorder),
            });
            let collector = KvEventCollector::new(host);
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank2 = engine.rank_worker(URL_BASE, 2, 4);
            let (rank1_url, rank2_url) = (rank1.url().to_string(), rank2.url().to_string());
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");
            registry.register(Arc::clone(&rank2)).expect("register r2");

            let listed = |url: &str| {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{url}\"")))
            };

            collector
                .on_worker_added(&rank0, SubscriptionKind::Events)
                .await;
            collector
                .on_worker_added(&rank1, SubscriptionKind::Events)
                .await;
            collector
                .on_worker_added(&rank2, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");
            assert!(listed(&rank2_url), "rank 2 publishes its series");

            let witness2 = Arc::downgrade(&rank2);
            registry.remove_by_url(&rank1_url);
            registry.remove_by_url(&rank2_url);
            drop(rank1);
            drop(rank2);

            collector.on_worker_removed(&rank1_url).await;
            series.run_upkeep();
            assert!(
                series.is_retired(&rank2_url),
                "roster rebuild must retain still-filed unregistered sibling until its purge"
            );

            collector.on_worker_removed(&rank2_url).await;
            assert!(
                !listed(&rank2_url),
                "rank 2 purge must not recreate retired series after earlier roster rebuild"
            );
            wait_until("rank 2 released after purge", || {
                witness2.strong_count() == 0
            })
            .await;
            series.run_upkeep();
            assert!(!series.is_retired(&rank2_url));
            collector.stop().await;
        });
    });
}

#[test]
fn a_carrier_removal_retains_siblings_through_removed_count_purge() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    struct CarrierPurgeSink {
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
        sibling_url: String,
    }
    impl KvEventSink for CarrierPurgeSink {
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
        fn removed_count(&self, (): ()) -> usize {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            metrics::with_local_recorder(&*self.recorder, || {
                metrics::gauge!("smg_kv_index_blocks", "worker" => self.sibling_url.clone())
                    .set(0.0);
                metrics::gauge!(
                    "smg_kv_event_degraded_ranks",
                    "worker" => self.sibling_url.clone()
                )
                .set(0.0);
            });
            2
        }
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }
    struct CarrierPurgeHost {
        sink: Arc<CarrierPurgeSink>,
    }
    impl KvEventHost for CarrierPurgeHost {
        type Sink = CarrierPurgeSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(
            &self,
            (): (),
            _: &Arc<dyn Worker>,
            _: &str,
        ) -> Option<KvEventFeed<CarrierPurgeSink>> {
            Some((Arc::clone(&self.sink), ()))
        }
        fn model_left(&self, _: &str) {}
    }

    const URL_BASE: &str = "grpc://carrier-purge-retain:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let (rank0_url, rank1_url) = (rank0.url().to_string(), rank1.url().to_string());
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let host = Arc::new(CarrierPurgeHost {
                sink: Arc::new(CarrierPurgeSink {
                    gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
                    recorder: Arc::clone(&recorder),
                    sibling_url: rank1_url.clone(),
                }),
            });
            let collector = Arc::new(KvEventCollector::new(host));
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");

            let listed = || {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{rank1_url}\"")))
            };

            collector
                .on_worker_added(&rank0, SubscriptionKind::Events)
                .await;
            collector
                .on_worker_added(&rank1, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");
            assert!(listed(), "rank 1 publishes its series");

            let witness1 = Arc::downgrade(&rank1);
            registry.remove_by_url(&rank0_url);
            registry.remove_by_url(&rank1_url);
            drop(rank0);
            drop(rank1);

            #[expect(clippy::disallowed_methods, reason = "test drives carrier removal")]
            let remove = tokio::spawn({
                let collector = Arc::clone(&collector);
                let url = rank0_url.clone();
                async move { collector.on_worker_removed(&url).await }
            });
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("carrier reached removed_count gate")
                .expect("gate sender alive");

            series.run_upkeep();
            assert!(
                series.is_retired(&rank1_url),
                "carrier removal must retain siblings through removed_count purge"
            );

            release_tx.send(()).expect("release removed_count gate");
            tokio::time::timeout(Duration::from_secs(5), remove)
                .await
                .expect("carrier removal finishes")
                .expect("removal task joins");
            assert!(
                !listed(),
                "carrier removed_count purge must not recreate retired sibling series"
            );
            wait_until("rank 1 released after carrier lift", || {
                witness1.strong_count() == 0
            })
            .await;
            series.run_upkeep();
            assert!(!series.is_retired(&rank1_url));
            collector.stop().await;
        });
    });
}

#[tokio::test]
async fn a_refused_events_carrier_leaves_the_ranks_their_loads_stream() {
    let base = "grpc://shared-refused:9000";
    let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(load_of(2, 91))]));
    let host = Arc::new(RecordingHost {
        refuses_open: true,
        ..Default::default()
    });
    let collector = KvEventCollector::new(Arc::clone(&host));
    let reached = Arc::new(Reached::default());
    collector.set_load_sink(&reached);
    let ranks: Vec<_> = (1..4)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    records(&reached, 1).await;

    let whole = engine.worker(base);
    collector
        .on_worker_added(&whole, SubscriptionKind::Events)
        .await;
    let rank_two = Bed::at(&ranks[1], 2, 91);
    assert_eq!(records(&reached, 2).await, [rank_two, rank_two]);
    let model = UNKNOWN_MODEL_ID;
    assert_eq!(
        host.calls(),
        [
            format!("enroll {model} {base}"),
            format!("open {model} {base}"),
            format!("model_left {model}"),
        ]
    );
    assert_eq!(reach(&collector, base).await, objects(&ranks));

    collector
        .on_worker_added(&whole, SubscriptionKind::Events)
        .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let calls = engine.calls();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(|(r, _)| r.loads_only));
    assert_eq!(host.calls().len(), 3);

    let again = engine.worker(base);
    collector
        .on_worker_added(&again, SubscriptionKind::Events)
        .await;
    assert_eq!(records(&reached, 3).await[2], rank_two);
    assert_eq!(host.calls().len(), 6);
    assert!(engine.calls().iter().all(|(r, _)| r.loads_only));
    collector.stop().await;
}

#[tokio::test]
async fn an_events_member_join_enrolls_and_restarts_when_host_requests_resync() {
    let base = "grpc://shared-enroll:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    let calls = |n| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(n));

    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    calls(1).await.expect("carrier subscribes");
    let first_slot = collector.slot_ids(ranks[0].url()).await;

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Events)
        .await;
    assert_eq!(collector.slot_ids(ranks[1].url()).await, first_slot);
    assert_eq!(engine.calls().len(), 1);
    assert!(ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    let model = UNKNOWN_MODEL_ID;
    assert!(host
        .calls()
        .contains(&format!("enroll_member {model} {base} {}", ranks[1].url())));

    host.resync_on_member.store(true, Ordering::Relaxed);
    collector
        .on_worker_added(&ranks[2], SubscriptionKind::Events)
        .await;
    calls(2).await.expect("resync restarts the engine stream");
    assert_ne!(collector.slot_ids(ranks[0].url()).await, first_slot);
    let recorded = host.calls();
    assert!(!recorded.iter().any(|c| c.starts_with("model_left")));
    collector.stop().await;
}

#[tokio::test]
async fn a_member_refused_for_capacity_retries_on_freed_place_and_resyncs() {
    let base = "grpc://shared-cap:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    let calls = |n| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(n));

    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    calls(1).await.expect("carrier subscribes");
    let first_slot = collector.slot_ids(ranks[0].url()).await;

    host.full_on_member.store(true, Ordering::Relaxed);
    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Events)
        .await;
    assert_eq!(engine.calls().len(), 1);
    let enrolled = |url: &str| {
        let needle = format!("enroll_member {UNKNOWN_MODEL_ID} {base} {url}");
        host.calls().iter().filter(|c| **c == needle).count()
    };
    assert_eq!(enrolled(ranks[1].url()), 1);

    host.full_on_member.store(false, Ordering::Relaxed);
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("refused live joiner retries and attaches", || {
        enrolled(ranks[1].url()) == 2
    })
    .await;
    assert_eq!(engine.calls().len(), 1);

    host.full_on_member.store(true, Ordering::Relaxed);
    collector
        .on_worker_added(&ranks[2], SubscriptionKind::Events)
        .await;
    assert_eq!(enrolled(ranks[2].url()), 1);

    host.full_on_member.store(false, Ordering::Relaxed);
    host.resync_on_member.store(true, Ordering::Relaxed);
    host.refused_at_open.lock().push(ranks[1].url().to_string());
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    calls(2).await.expect("resync retry restarts shared stream");
    assert_ne!(collector.slot_ids(ranks[0].url()).await, first_slot);
    host.resync_on_member.store(false, Ordering::Relaxed);
    let before = enrolled(ranks[1].url());
    wait_until("open-time refused member marked waiting", || {
        host.refused_at_open.lock().is_empty()
    })
    .await;
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("open-time refused member retries on freed place", || {
        enrolled(ranks[1].url()) > before
    })
    .await;
    collector.stop().await;
}

#[tokio::test]
async fn a_same_url_non_carrier_events_replacement_swaps_without_restart() {
    let base = "grpc://shared-swap:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..2)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribes");
    let slot_before = collector.slot_ids(ranks[0].url()).await;

    let replacement = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&replacement, SubscriptionKind::Events)
        .await;
    assert_eq!(collector.slot_ids(ranks[0].url()).await, slot_before);
    assert_eq!(engine.calls().len(), 1);
    assert!(!host.calls().iter().any(|c| c.starts_with("remove_member")));
    assert_eq!(
        reach(&collector, ranks[0].url()).await,
        objects([&ranks[0], &replacement])
    );
    assert!(!ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    assert!(replacement
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    collector.stop().await;
}

#[tokio::test]
async fn a_waiting_member_promoted_to_carrier_clears_waiting_and_hands_freed_place_to_waiter() {
    let base = "grpc://shared-promote-wait:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    let calls = |n| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(n));
    let enrolled = |url: &str| {
        let needle = format!("enroll_member {UNKNOWN_MODEL_ID} {base} {url}");
        host.calls().iter().filter(|c| **c == needle).count()
    };

    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Events)
        .await;
    calls(1).await.expect("carrier subscribes");

    host.full_on_member.store(true, Ordering::Relaxed);
    for worker in &ranks[1..] {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }

    collector.on_worker_removed(ranks[0].url()).await;
    calls(2).await.expect("promoted carrier subscribes");
    let r1_before = enrolled(ranks[1].url());
    let r2_before = enrolled(ranks[2].url());
    {
        let handles = collector.worker_handles.lock().await;
        assert!(
            !handles
                .member(base, ranks[1].url())
                .is_some_and(|m| m.waiting_for_place),
            "promoted carrier must clear waiting_for_place"
        );
        assert!(
            handles
                .member(base, ranks[2].url())
                .is_some_and(|m| m.waiting_for_place),
            "unpromoted sibling keeps waiting_for_place"
        );
    }

    host.full_on_member.store(false, Ordering::Relaxed);
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("waiting sibling claims the single freed place", || {
        enrolled(ranks[2].url()) == r2_before + 1
    })
    .await;
    assert_eq!(
        enrolled(ranks[1].url()),
        r1_before,
        "promoted carrier must not be re-enrolled on freed place"
    );
    assert!(!collector.has_waiting.load(Ordering::Acquire));
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_open_time_refusal_does_not_re_wait_a_same_url_replacement_that_attached_first() {
    use std::{future::Future as _, sync::mpsc as std_mpsc};

    struct GatedRefusalHost {
        refused: parking_lot::Mutex<Vec<String>>,
        entered: parking_lot::Mutex<Option<std_mpsc::Sender<()>>>,
        release: parking_lot::Mutex<Option<std_mpsc::Receiver<()>>>,
        done: parking_lot::Mutex<Option<std_mpsc::Sender<()>>>,
        enroll_calls: AtomicUsize,
    }

    impl KvEventHost for GatedRefusalHost {
        type Sink = NullSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            if let Some(tx) = self.entered.lock().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release.lock().take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            if let Some(tx) = self.done.lock().take() {
                let _ = tx.send(());
            }
            Some((Arc::new(NullSink), ()))
        }

        fn enroll_member_checked(
            &self,
            _: &str,
            worker: &Arc<dyn Worker>,
            _: &str,
        ) -> MemberEnroll {
            self.enroll_calls.fetch_add(1, Ordering::AcqRel);
            self.refused.lock().retain(|u| u != worker.url());
            MemberEnroll::Attached
        }

        fn take_refused_members(&self, _: &str) -> Vec<String> {
            std::mem::take(&mut *self.refused.lock())
        }
    }

    let base = "grpc://shared-open-refuse-swap:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1_v1 = engine.rank_worker(base, 1, 4);
    let rank1_v2 = engine.rank_worker(base, 1, 4);
    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let (done_tx, done_rx) = std_mpsc::channel();
    let host = Arc::new(GatedRefusalHost {
        refused: parking_lot::Mutex::new(vec![rank1_v1.url().to_string()]),
        entered: parking_lot::Mutex::new(Some(entered_tx)),
        release: parking_lot::Mutex::new(Some(release_rx)),
        done: parking_lot::Mutex::new(Some(done_tx)),
        enroll_calls: AtomicUsize::new(0),
    });
    let collector = KvEventCollector::new(Arc::clone(&host));

    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("carrier entered open");

    collector
        .on_worker_added(&rank1_v1, SubscriptionKind::Events)
        .await;
    host.refused.lock().push(rank1_v1.url().to_string());

    let slot_guard = collector.worker_handles.lock().await;
    let mut swap = Box::pin(collector.on_worker_added(&rank1_v2, SubscriptionKind::Events));
    std::future::poll_fn(|cx| {
        assert!(swap.as_mut().poll(cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;

    let _ = release_tx.send(());
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("carrier finished open");
    tokio::time::sleep(Duration::from_millis(20)).await;
    drop(slot_guard);
    swap.await;

    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier subscribed");
    assert!(
        !collector
            .worker_handles
            .lock()
            .await
            .member(base, rank1_v2.url())
            .is_some_and(|m| m.waiting_for_place),
        "stale open-time refusal must not re-flag an attached replacement"
    );
    assert!(!collector.has_waiting.load(Ordering::Acquire));
    let calls_before = host.enroll_calls.load(Ordering::Acquire);
    let asked = Arc::new(AtomicBool::new(false));
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::clone(&asked)));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!asked.load(Ordering::Acquire));
    assert_eq!(host.enroll_calls.load(Ordering::Acquire), calls_before);
    collector.stop().await;
}

#[test]
fn a_same_url_non_carrier_swap_preserves_the_degraded_ranks_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let base = "grpc://shared-swap-degraded:9000";
            let engine = ScriptedEngine::new(Script::Open);
            let host = Arc::new(RecordingHost::default());
            let collector = KvEventCollector::new(host);
            let rank0 = engine.rank_worker(base, 0, 4);
            let rank1 = engine.rank_worker(base, 1, 4);
            for worker in [&rank0, &rank1] {
                collector
                    .on_worker_added(worker, SubscriptionKind::Events)
                    .await;
            }
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");

            Metrics::set_kv_event_degraded_ranks(rank1.url(), 1);
            let expected = format!(
                "smg_kv_event_degraded_ranks{{worker=\"{}\"}} 1",
                rank1.url()
            );
            assert!(handle.render().lines().any(|line| line == expected));

            let replacement = engine.rank_worker(base, 1, 4);
            collector
                .on_worker_added(&replacement, SubscriptionKind::Events)
                .await;
            let rendered = handle.render();
            assert!(
                rendered.lines().any(|line| line == expected),
                "same-URL swap must preserve degraded gauge; got:\n{rendered}"
            );
            collector.stop().await;
        });
    });
}

#[test]
fn a_same_url_non_carrier_swap_initializes_kv_counters_without_resetting_degraded_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let base = "grpc://shared-swap-counters:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(host);
    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    runtime.block_on(async {
        for worker in [&rank0, &rank1] {
            collector
                .on_worker_added(worker, SubscriptionKind::Events)
                .await;
        }
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
            .await
            .expect("carrier subscribes");
    });

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            Metrics::set_kv_event_degraded_ranks(rank1.url(), 1);
            let replacement = engine.rank_worker(base, 1, 4);
            collector
                .on_worker_added(&replacement, SubscriptionKind::Events)
                .await;
            let rendered = handle.render();
            let degraded = format!(
                "smg_kv_event_degraded_ranks{{worker=\"{}\"}} 1",
                rank1.url()
            );
            let missed = format!(
                "smg_kv_event_missed_batches_total{{worker=\"{}\"}} 0",
                rank1.url()
            );
            assert!(
                rendered.lines().any(|line| line == degraded),
                "same-URL swap must keep degraded gauge; got:\n{rendered}"
            );
            assert!(
                rendered.lines().any(|line| line == missed),
                "same-URL swap must initialize KV counter baselines; got:\n{rendered}"
            );
            collector.stop().await;
        });
    });
}

#[tokio::test]
async fn a_replacement_joining_streamless_loads_only_wait_retires_inherited_wedge() {
    use crate::health::liveness;

    struct ToggleLoadsOnlyHost(AtomicBool);

    impl KvEventHost for ToggleLoadsOnlyHost {
        type Sink = NullSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            Some((Arc::new(NullSink), ()))
        }

        fn open_stream(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> KvEventOpen<NullSink> {
            if self.0.load(Ordering::Acquire) {
                KvEventOpen::LoadsOnly
            } else {
                KvEventOpen::Feed((Arc::new(NullSink), ()))
            }
        }
    }

    let base = "grpc://shared-streamless-wedge:9000";
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Refuse(Status::unimplemented("no stream")),
        Script::Open,
    ]));
    let host = Arc::new(ToggleLoadsOnlyHost(AtomicBool::new(true)));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank_worker(base, 0, 4);
    let old1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("rank0");
    registry.register(Arc::clone(&old1)).expect("old1");

    let rt0 = rank0.runtime_state().expect("rank0 runtime");
    let rt1 = old1.runtime_state().expect("rank1 runtime");
    liveness::on_load_report(
        &rank0,
        Some(rt0.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    liveness::on_load_report(
        &old1,
        Some(rt1.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    assert_eq!(old1.stall_reason(), Some(StallReason::Wedged));

    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&old1, SubscriptionKind::Events)
        .await;

    let new1 = engine.rank_worker(base, 1, 4);
    registry.register_or_replace(Arc::clone(&new1));
    let new1_rt = new1.runtime_state().expect("new1 runtime");
    assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
    assert!(new1_rt.engine_stalled());

    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("loads-only fallback attempted SubscribeKvEvents");
    wait_until("carrier retired rank0's stall on UNIMPLEMENTED", || {
        rank0.stall_reason().is_none() && !rt0.engine_stalled()
    })
    .await;
    assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
    assert!(new1_rt.engine_stalled());

    collector
        .on_worker_added(&new1, SubscriptionKind::Events)
        .await;
    liveness::on_load_poll(&new1, Some(new1_rt.as_ref()), 0);
    assert_eq!(
        new1.stall_reason(),
        None,
        "replacement joining streamless LoadsOnly wait must retire inherited Wedged veto"
    );
    assert!(!new1_rt.engine_stalled());

    host.0.store(false, Ordering::Release);
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("carrier opened live Events stream at freed place");

    liveness::on_load_report(
        &new1,
        Some(new1_rt.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
    let new1_v2 = engine.rank_worker(base, 1, 4);
    registry.register_or_replace(Arc::clone(&new1_v2));
    collector
        .on_worker_added(&new1_v2, SubscriptionKind::Events)
        .await;
    assert_eq!(
        new1_v2.stall_reason(),
        Some(StallReason::Wedged),
        "replacement joining a live stream reopened from streamless wait keeps its Wedged veto"
    );
    assert!(new1_v2.runtime_state().unwrap().engine_stalled());
    collector.stop().await;
}

#[derive(Clone, Debug)]
struct GatedLoadsEngine {
    inner: ScriptedEngine,
    entered: Arc<parking_lot::Mutex<Option<oneshot::Sender<()>>>>,
    release: Arc<parking_lot::Mutex<Option<oneshot::Receiver<()>>>>,
}

impl GatedLoadsEngine {
    fn new() -> (Self, oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let engine = Self {
            inner: ScriptedEngine::new(Script::Open),
            entered: Arc::new(parking_lot::Mutex::new(Some(entered_tx))),
            release: Arc::new(parking_lot::Mutex::new(Some(release_rx))),
        };
        (engine, entered_rx, release_tx)
    }

    fn rank(&self, base: &str, rank: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .dp_config(rank, 4)
                .build(),
        )
    }
}

#[async_trait]
impl EngineConnection for GatedLoadsEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        unserved()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        unserved()
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
        self.inner.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        if let Some(tx) = self.entered.lock().take() {
            let _ = tx.send(());
        }
        let rx = self.release.lock().take();
        if let Some(rx) = rx {
            let _ = rx.await;
        }
        Err(Status::unimplemented("no loads fallback"))
    }
}

#[async_trait]
impl EngineConnector for GatedLoadsEngine {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

struct CountingNullSink(Arc<AtomicUsize>);

impl KvEventSink for CountingNullSink {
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

    fn removed(&self, (): ()) {
        self.0.fetch_add(1, Ordering::Release);
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn set_block_size(&self, _: &str, _: u32) {}
}

struct ToggleOpenHost {
    loads_only: AtomicBool,
    opens: AtomicUsize,
    removed: Arc<AtomicUsize>,
}

impl ToggleOpenHost {
    fn new(loads_only: bool) -> Self {
        Self {
            loads_only: AtomicBool::new(loads_only),
            opens: AtomicUsize::new(0),
            removed: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl KvEventHost for ToggleOpenHost {
    type Sink = CountingNullSink;
    type Ticket = ();

    fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

    fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<CountingNullSink>> {
        Some((Arc::new(CountingNullSink(Arc::clone(&self.removed))), ()))
    }

    fn open_stream(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> KvEventOpen<CountingNullSink> {
        if self.loads_only.load(Ordering::Acquire) {
            KvEventOpen::LoadsOnly
        } else {
            self.opens.fetch_add(1, Ordering::Release);
            KvEventOpen::Feed((Arc::new(CountingNullSink(Arc::clone(&self.removed))), ()))
        }
    }
}

#[tokio::test]
async fn queued_place_colliding_with_loads_only_unimplemented_opens_early_and_stops() {
    let base = "grpc://queued-place-early-open:9000";
    let (engine, entered_rx, release_tx) = GatedLoadsEngine::new();
    let host = Arc::new(ToggleOpenHost::new(true));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank(base, 0);
    registry.register(Arc::clone(&rank0)).expect("rank0");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("loads-only fallback started")
        .expect("entered sender alive");

    let slot_guard = collector.worker_handles.lock().await;
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("place future queued on slots lock", || {
        Arc::strong_count(&collector.worker_handles) == 2
    })
    .await;

    let _ = release_tx.send(());
    wait_until("streamless transition queued behind place", || {
        Arc::strong_count(&collector.worker_handles) == 3
    })
    .await;

    host.loads_only.store(false, Ordering::Release);
    drop(slot_guard);

    tokio::time::timeout(Duration::from_secs(2), engine.inner.wait_calls(1))
        .await
        .expect(
            "queued place must open live Feed during streamless transition without deadlocking",
        );
    assert_eq!(host.opens.load(Ordering::Acquire), 1);

    tokio::time::timeout(Duration::from_secs(2), collector.stop())
        .await
        .expect("stop must not deadlock after early open");
}

#[tokio::test]
async fn queued_place_still_refused_during_loads_only_unimplemented_enters_streamless_and_stops() {
    use crate::health::liveness;

    let base = "grpc://queued-place-still-refused:9000";
    let (engine, entered_rx, release_tx) = GatedLoadsEngine::new();
    let host = Arc::new(ToggleOpenHost::new(true));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank(base, 0);
    let old1 = engine.rank(base, 1);
    registry.register(Arc::clone(&rank0)).expect("rank0");
    registry.register(Arc::clone(&old1)).expect("old1");

    let rt1 = old1.runtime_state().expect("old1 runtime");
    liveness::on_load_report(
        &old1,
        Some(rt1.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(old1.stall_reason(), Some(StallReason::Wedged));

    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&old1, SubscriptionKind::Events)
        .await;

    let new1 = engine.rank(base, 1);
    registry.register_or_replace(Arc::clone(&new1));
    let new1_rt = new1.runtime_state().expect("new1 runtime");
    assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
    assert!(new1_rt.engine_stalled());

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("loads-only fallback started")
        .expect("entered sender alive");

    let slot_guard = collector.worker_handles.lock().await;
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("place future queued on slots lock", || {
        Arc::strong_count(&collector.worker_handles) == 2
    })
    .await;

    let _ = release_tx.send(());
    wait_until("streamless transition queued behind place", || {
        Arc::strong_count(&collector.worker_handles) == 3
    })
    .await;

    drop(slot_guard);

    tokio::time::timeout(
        Duration::from_secs(2),
        collector.on_worker_added(&new1, SubscriptionKind::Events),
    )
    .await
    .expect("replacement join must not deadlock behind queued place");
    liveness::on_load_poll(&new1, Some(new1_rt.as_ref()), 0);
    assert_eq!(
        new1.stall_reason(),
        None,
        "streamless transition after still-refused place must retire replacement wedge"
    );
    assert!(!new1_rt.engine_stalled());
    assert_eq!(host.opens.load(Ordering::Acquire), 0);

    tokio::time::timeout(Duration::from_secs(2), collector.stop())
        .await
        .expect("stop must not deadlock in streamless wait");
}

#[tokio::test]
async fn stop_queued_behind_colliding_place_and_streamless_transition_cleans_up_early_open() {
    use std::{future::Future, task::Context};

    let base = "grpc://queued-place-stop-race:9000";
    let (engine, entered_rx, release_tx) = GatedLoadsEngine::new();
    let host = Arc::new(ToggleOpenHost::new(true));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank(base, 0);
    registry.register(Arc::clone(&rank0)).expect("rank0");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("loads-only fallback started")
        .expect("entered sender alive");

    let slot_guard = collector.worker_handles.lock().await;
    let _ = collector
        .freed_places
        .send((Arc::from(UNKNOWN_MODEL_ID), Arc::default()));
    wait_until("place future queued on slots lock", || {
        Arc::strong_count(&collector.worker_handles) == 2
    })
    .await;

    let _ = release_tx.send(());
    wait_until("streamless transition queued behind place", || {
        Arc::strong_count(&collector.worker_handles) == 3
    })
    .await;

    let mut stop = std::pin::pin!(collector.stop());
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    assert!(
        Future::poll(stop.as_mut(), &mut cx).is_pending(),
        "stop queues behind place and the streamless transition"
    );

    host.loads_only.store(false, Ordering::Release);
    drop(slot_guard);

    tokio::time::timeout(Duration::from_secs(2), stop)
        .await
        .expect("queued stop must not deadlock behind colliding place");
    assert_eq!(
        host.removed.load(Ordering::Acquire),
        host.opens.load(Ordering::Acquire),
        "early-opened Feed must be removed cleanly on stop"
    );
    assert_eq!(host.opens.load(Ordering::Acquire), 1);
}

#[derive(Debug, Default)]
struct BlockingConnectEngine {
    entered: tokio::sync::Notify,
}

#[async_trait]
impl EngineConnector for BlockingConnectEngine {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.entered.notify_waiters();
        std::future::pending().await
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.entered.notify_waiters();
        std::future::pending().await
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug)]
struct PanicOnceThenFed {
    panicked: AtomicBool,
    fed: FedEngine,
}

#[async_trait]
impl EngineConnector for PanicOnceThenFed {
    async fn connect_grpc(
        &self,
        url: &str,
        rt: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        assert!(
            self.panicked.swap(true, Ordering::AcqRel),
            "simulated engine_connection panic before Subscribed::Stream"
        );
        self.fed.connect_grpc(url, rt).await
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.fed.connect_zmq(link).await
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn shared_loads_restart_blocked_in_engine_connection_retires_stall_on_stop() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, load::monitor::WorkerMonitor, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let host = Arc::new(RecordingHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let base_url = "grpc://127.0.0.1:76";
    let blocking = Arc::new(BlockingConnectEngine::default());
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .dp_config(0, 2)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connector(Arc::clone(&blocking) as Arc<dyn EngineConnector>)
            .dp_config(1, 2)
            .build(),
    );
    for worker in [&rank0, &rank1] {
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(worker)).expect("register");
    }

    collector
        .on_worker_added_retrying(&rank0, SubscriptionKind::Loads)
        .await;

    let shared = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
        Some(Slot::Active(sub)) => sub,
        _ => panic!("expected active shared Loads slot"),
    };
    let _ = old_sub.shutdown_tx.send(());
    let _ = old_sub.handle.await;

    let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
    let (loads_done_tx, loads_done_rx) = watch::channel(());
    let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
    let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
    let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
    let loads_roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([&rank0])));
    let loads_roster_obs = Arc::clone(&loads_roster);
    let loads_roster_weak = Arc::downgrade(&loads_roster);
    let loads_key_task = shared.clone();
    let collector_task = Arc::clone(&collector);
    #[expect(
        clippy::disallowed_methods,
        reason = "test stand-in subscription task awaited before test exit"
    )]
    let loads_handle = tokio::spawn(async move {
        let _roster = loads_roster;
        let _ = loads_shutdown_rx.await;
        let _ = loads_entered_tx.send(());
        let _ = loads_release_rx.await;
        drop(_roster);
        let start = collector_task.start();
        KvEventCollector::<RecordingHost>::lift_turn(
            &start,
            &loads_key_task,
            loads_id,
            false,
            &OnceLock::new(),
            None,
        )
        .await;
        drop(loads_done_tx);
    });
    collector.worker_handles.lock().await.insert(
        shared.clone(),
        Slot::Active(WorkerSubscription {
            id: loads_id,
            handle: loads_handle,
            model_id: "m".to_string(),
            kind: SubscriptionKind::Loads,
            worker_url: rank0.url().to_string(),
            roster: loads_roster_weak,
            runtime: rank0.runtime_state().as_ref().map(Arc::downgrade),
            shutdown_tx: loads_shutdown_tx,
            done: loads_done_rx,
            join_error: metrics::Counter::noop(),
            unavailable: metrics::Gauge::noop(),
            started: Arc::new(AtomicBool::new(true)),
            drained_members: Arc::default(),
            ended: false,
            streamless: false,
        }),
    );

    collector
        .on_worker_added_retrying(&rank1, SubscriptionKind::Loads)
        .await;
    loads_roster_obs.load().mark_connected();
    monitor.apply_pushed_load(&rank1, 1, &stalled_load, Instant::now());
    monitor.flush_pushed_for_test();
    let rt1 = rank1.runtime_state().expect("runtime 1");
    assert!(rt1.engine_stalled());
    assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));

    let mut cx = Context::from_waker(Waker::noop());
    registry.remove_by_url(rank0.url());
    let mut rank0_remove = Box::pin(collector.on_worker_removed(rank0.url()));
    assert!(
        rank0_remove.as_mut().poll(&mut cx).is_pending(),
        "rank 0 removal must park awaiting shared Loads shutdown"
    );
    tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
        .await
        .expect("stand-in Loads task received shutdown")
        .expect("entered channel open");

    let mut rank1_waiter =
        Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
    assert!(
        rank1_waiter.as_mut().poll(&mut cx).is_pending(),
        "rank 1 retrying add must park on Removing reservation"
    );
    {
        let handles = collector
            .worker_handles
            .try_lock()
            .expect("rank 1 waiter releases slot lock before awaiting Removing");
        assert!(matches!(handles.get(&shared), Some(Slot::Removing(_))));
        assert_eq!(handles.join_gen(&rank1), 1);
    }

    let entered_connect = blocking.entered.notified();
    tokio::pin!(entered_connect);
    entered_connect.as_mut().enable();
    let _ = loads_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), rank0_remove)
        .await
        .expect("rank 0 removal completed and restarted shared Loads for rank 1");
    tokio::time::timeout(Duration::from_secs(5), entered_connect)
        .await
        .expect("restarted shared Loads task blocked inside engine_connection()");

    tokio::time::timeout(Duration::from_secs(5), collector.stop())
        .await
        .expect("stop() exited restarted shared Loads task blocked in engine_connection()");
    assert_eq!(
        collector.worker_handles.lock().await.join_gen(&rank1),
        2,
        "stop() drain observed started restart task and bumped rank 1 join_gen"
    );

    tokio::time::timeout(Duration::from_secs(5), rank1_waiter)
        .await
        .expect("parked rank 1 waiter completed after stop()");
    assert!(
        !rt1.engine_stalled(),
        "shared Loads restart exiting without Subscribed::Stream must retire rank 1's engine_stalled on stop()"
    );
    liveness::on_load_poll(&rank1, Some(&rt1), 0);
    liveness::sweep_with(
        &rank1,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(60),
    );
    assert_eq!(
        rank1.stall_reason(),
        None,
        "fallback polls must not keep rank 1 Wedged after unconnected shared Loads restart exits on stop()"
    );

    let fed = FedEngine::default();
    let registry2 = Arc::new(WorkerRegistry::new());
    let monitor2 = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry2),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let collector2 = Arc::new(KvEventCollector::new(Arc::new(RecordingHost::default())));
    collector2.set_worker_registry(&registry2);
    collector2.set_load_sink(&monitor2);

    let base_url2 = "grpc://127.0.0.1:77";
    let r0 = fed.rank(base_url2, 0);
    let r1 = fed.rank(base_url2, 1);
    for worker in [&r0, &r1] {
        worker.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(worker)).expect("register");
    }
    collector2
        .on_worker_added_retrying(&r0, SubscriptionKind::Loads)
        .await;
    collector2
        .on_worker_added_retrying(&r1, SubscriptionKind::Loads)
        .await;
    wait_until("connected shared Loads subscribed", || fed.calls() >= 1).await;
    let calls_before = fed.calls();
    registry2.remove_by_url(r0.url());
    collector2.on_worker_removed(r0.url()).await;
    wait_until("restarted shared Loads reached Subscribed::Stream", || {
        fed.calls() > calls_before
    })
    .await;
    fed.send_load(1, stalled_load);
    let rt1_conn = r1.runtime_state().expect("runtime 1 connected");
    wait_until("connected shared Loads pushed fresh stall", || {
        monitor2.flush_pushed_for_test();
        rt1_conn.engine_stalled()
    })
    .await;
    assert_eq!(r1.stall_reason(), Some(StallReason::Wedged));

    tokio::time::timeout(Duration::from_secs(5), collector2.stop())
        .await
        .expect("stop() finished connected shared Loads task");
    assert!(
        rt1_conn.engine_stalled(),
        "shared Loads restart that reached Subscribed::Stream must preserve its fresh engine_stalled across stop()"
    );
    liveness::on_load_poll(&r1, Some(&rt1_conn), 0);
    liveness::sweep_with(
        &r1,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(60),
    );
    assert_eq!(
        r1.stall_reason(),
        Some(StallReason::Wedged),
        "connected shared Loads stream's fresh Wedged veto must survive stop()"
    );

    // Real-stream predecessor: deliver rank 1's stall through rank 0's live Loads stream
    // (`for_rank_connected`), then remove rank 0 so rank 1's respawn blocks in `engine_connection`.
    let fed_prev = FedEngine::default();
    let blocking_next = Arc::new(BlockingConnectEngine::default());
    let registry3 = Arc::new(WorkerRegistry::new());
    let monitor3 = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry3),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let collector3 = KvEventCollector::new(Arc::new(RecordingHost::default()));
    collector3.set_worker_registry(&registry3);
    collector3.set_load_sink(&monitor3);

    let base_url3 = "grpc://127.0.0.1:79";
    let prev_r0 = fed_prev.rank(base_url3, 0);
    let prev_r1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url3)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connector(Arc::clone(&blocking_next) as Arc<dyn EngineConnector>)
            .dp_config(1, 4)
            .build(),
    );
    for worker in [&prev_r0, &prev_r1] {
        worker.set_status(WorkerStatus::Ready);
        registry3.register(Arc::clone(worker)).expect("register");
    }
    collector3
        .on_worker_added_retrying(&prev_r0, SubscriptionKind::Loads)
        .await;
    collector3
        .on_worker_added_retrying(&prev_r1, SubscriptionKind::Loads)
        .await;
    wait_until("predecessor shared Loads subscribed", || {
        fed_prev.calls() >= 1
    })
    .await;
    let stalled_prev = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    fed_prev.send_load(1, stalled_prev);
    let rt1_prev = prev_r1.runtime_state().expect("runtime 1 prev");
    wait_until("predecessor Loads pushed stall to rank 1", || {
        monitor3.flush_pushed_for_test();
        rt1_prev.engine_stalled()
    })
    .await;
    assert_eq!(prev_r1.stall_reason(), Some(StallReason::Wedged));

    let entered_restart = blocking_next.entered.notified();
    tokio::pin!(entered_restart);
    entered_restart.as_mut().enable();
    registry3.remove_by_url(prev_r0.url());
    collector3.on_worker_removed(prev_r0.url()).await;
    tokio::time::timeout(Duration::from_secs(5), entered_restart)
        .await
        .expect("restarted shared Loads task blocked in engine_connection()");

    tokio::time::timeout(Duration::from_secs(5), collector3.stop())
        .await
        .expect("stop() exited restarted shared Loads task");
    assert!(
        !rt1_prev.engine_stalled(),
        "restarted shared Loads task must not inherit predecessor stream's connected flag on stop()"
    );
    liveness::on_load_poll(&prev_r1, Some(&rt1_prev), 0);
    liveness::sweep_with(
        &prev_r1,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(60),
    );
    assert_eq!(
        prev_r1.stall_reason(),
        None,
        "fallback polls must not preserve Wedged after unconnected shared Loads restart exits on stop()"
    );
}

#[tokio::test]
async fn detached_unopened_events_task_after_drop_preserves_newer_loads_wedged_veto() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, load::monitor::WorkerMonitor, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let fed = FedEngine::default();
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let host = Arc::new(RecordingHost {
        refuses_open: true,
        ..Default::default()
    });
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let rank0 = fed.rank("grpc://127.0.0.1:78", 0);
    rank0.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&rank0)).expect("register");
    let slot_key = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));

    collector
        .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("unopened Events task reached pause after Skip and slots.upgrade()")
        .expect("entered channel open");

    let mut cx = Context::from_waker(Waker::noop());
    let mut switch =
        Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads)));
    assert!(
        switch.as_mut().poll(&mut cx).is_pending(),
        "Events -> Loads switch must park awaiting paused Events task removal"
    );
    let mut events_done = {
        let handles = collector
            .worker_handles
            .try_lock()
            .expect("switch releases slot lock before awaiting removal");
        assert!(handles.key_of(rank0.url()).is_none());
        match handles.get(&slot_key) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation on Events slot"),
        }
    };

    drop(switch);

    monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
    monitor.flush_pushed_for_test();
    let rt0 = rank0.runtime_state().expect("runtime 0");
    assert!(rt0.engine_stalled());
    assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    {
        let handles = collector.worker_handles.lock().await;
        assert!(matches!(handles.get(&slot_key), Some(Slot::Removing(_))));
    }

    drop(collector);

    let _ = release_tx.send(());
    assert!(
        tokio::time::timeout(Duration::from_secs(5), events_done.changed())
            .await
            .expect("paused Events task completed lift_turn after Drop")
            .is_err(),
        "done watch closes when paused Events task finishes"
    );
    assert!(
        rt0.engine_stalled(),
        "detached unopened Events task after Drop must not erase newer stream's engine_stalled"
    );
    liveness::on_load_poll(&rank0, Some(&rt0), 0);
    liveness::sweep_with(
        &rank0,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(60),
    );
    assert_eq!(
        rank0.stall_reason(),
        Some(StallReason::Wedged),
        "detached unopened Events task after Drop must preserve newer stream's Wedged veto"
    );

    let fed2 = FedEngine::default();
    let panic_then_fed = Arc::new(PanicOnceThenFed {
        panicked: AtomicBool::new(false),
        fed: fed2,
    });
    let registry2 = Arc::new(WorkerRegistry::new());
    let monitor2 = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry2),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let collector2 = KvEventCollector::new(Arc::new(RecordingHost {
        loads_only_open: true,
        ..Default::default()
    }));
    collector2.set_worker_registry(&registry2);
    collector2.set_load_sink(&monitor2);

    let base_url2 = "grpc://127.0.0.1:79";
    let panic_rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url2)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connector(Arc::clone(&panic_then_fed) as Arc<dyn EngineConnector>)
            .dp_config(0, 2)
            .build(),
    );
    let panic_rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url2)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connector(Arc::clone(&panic_then_fed) as Arc<dyn EngineConnector>)
            .dp_config(1, 2)
            .build(),
    );
    for worker in [&panic_rank0, &panic_rank1] {
        worker.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(worker)).expect("register");
    }
    let (entered2_tx, entered2_rx) = oneshot::channel();
    let (release2_tx, release2_rx) = oneshot::channel();
    *collector2.before_lift_turn.lock() = Some((entered2_tx, release2_rx));

    let mut add0 =
        Box::pin(collector2.reconcile_worker(&panic_rank0, |_| Some(SubscriptionKind::Loads)));
    let mut add1 =
        Box::pin(collector2.reconcile_worker(&panic_rank1, |_| Some(SubscriptionKind::Loads)));
    assert!(add0.as_mut().poll(&mut cx).is_ready());
    assert!(add1.as_mut().poll(&mut cx).is_ready());
    tokio::time::timeout(Duration::from_secs(5), entered2_rx)
        .await
        .expect("panicked unconnected Loads task paused before lift_turn")
        .expect("entered2 channel open");

    monitor2.apply_pushed_load(&panic_rank1, 1, &stalled_load, Instant::now());
    monitor2.flush_pushed_for_test();
    let rt_p1 = panic_rank1.runtime_state().expect("runtime p1");
    assert!(rt_p1.engine_stalled());

    collector2.reconcile_worker(&panic_rank0, |_| None).await;
    monitor2.apply_pushed_load(&panic_rank0, 0, &stalled_load, Instant::now());
    monitor2.flush_pushed_for_test();
    let rt_p0 = panic_rank0.runtime_state().expect("runtime p0");
    assert!(rt_p0.engine_stalled());
    assert_eq!(panic_rank0.stall_reason(), Some(StallReason::Wedged));

    let mut stop2 = Box::pin(collector2.stop());
    assert!(
        stop2.as_mut().poll(&mut cx).is_pending(),
        "stop() must drain slots and park awaiting paused Loads task"
    );
    let _ = release2_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), stop2)
        .await
        .expect("stop() completed once paused Loads task exited");
    assert!(
        rt_p0.engine_stalled(),
        "drained unconnected Loads task must not erase departed rank 0's newer engine_stalled"
    );
    assert_eq!(
        panic_rank0.stall_reason(),
        Some(StallReason::Wedged),
        "departed rank 0's newer Wedged veto must survive drained Loads task exit"
    );
    assert!(
        !rt_p1.engine_stalled(),
        "still-member rank 1 must have inherited stall retired when drained unconnected Loads task exits"
    );
}

#[derive(Clone, Debug, Default)]
struct LiveEventsEngine(Arc<LiveEventsState>);

#[derive(Debug, Default)]
struct LiveEventsState {
    streams: parking_lot::Mutex<Vec<mpsc::UnboundedSender<KvEventBatch>>>,
    opened: tokio::sync::Notify,
    opened_count: AtomicUsize,
}

impl LiveEventsEngine {
    fn rank(&self, base: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .dp_config(rank, size)
                .build(),
        )
    }

    fn opened_count(&self) -> usize {
        self.0.opened_count.load(Ordering::SeqCst)
    }

    fn close_streams(&self) {
        self.0.streams.lock().clear();
    }

    fn send_kv_batch(&self, dp_rank: i32, sequence_number: u64) {
        let batch = KvEventBatch {
            sequence_number,
            dp_rank: Some(dp_rank),
            ..Default::default()
        };
        for tx in self.0.streams.lock().iter() {
            let _ = tx.send(batch.clone());
        }
    }

    fn send_load(&self, dp_rank: i32, load: EngineLoad) {
        let batch = KvEventBatch {
            dp_rank: Some(dp_rank),
            load: Some(load),
            ..Default::default()
        };
        for tx in self.0.streams.lock().iter() {
            let _ = tx.send(batch.clone());
        }
    }
}

#[derive(Clone)]
struct LiveEventsTransport(Arc<LiveEventsState>);

impl tonic::codegen::Service<http::Request<tonic::body::Body>> for LiveEventsTransport {
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<tonic::body::Body>) -> Self::Future {
        let state = Arc::clone(&self.0);
        Box::pin(async move {
            let codec = tonic_prost::ProstCodec::<
                KvEventBatch,
                crate::common_proto::SubscribeKvEventsRequest,
            >::default();
            Ok(tonic::server::Grpc::new(codec)
                .server_streaming(LiveEventsService(state), request)
                .await)
        })
    }
}

struct LiveEventsService(Arc<LiveEventsState>);

impl tonic::server::ServerStreamingService<crate::common_proto::SubscribeKvEventsRequest>
    for LiveEventsService
{
    type Response = KvEventBatch;
    type ResponseStream = futures::stream::BoxStream<'static, Result<KvEventBatch, Status>>;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Self::ResponseStream>, Status>;

    fn call(
        &mut self,
        _: tonic::Request<crate::common_proto::SubscribeKvEventsRequest>,
    ) -> Self::Future {
        let state = Arc::clone(&self.0);
        Box::pin(async move {
            let (tx, rx) = mpsc::unbounded_channel();
            state.streams.lock().push(tx);
            state.opened_count.fetch_add(1, Ordering::SeqCst);
            state.opened.notify_waiters();
            let stream = futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|batch| (Ok(batch), rx))
            });
            Ok(tonic::Response::new(Box::pin(stream) as _))
        })
    }
}

#[async_trait]
impl EngineConnection for LiveEventsEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        unserved()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        unserved()
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        unserved()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        unserved()
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
        let path = http::uri::PathAndQuery::from_static("/live.Engine/SubscribeKvEvents");
        let codec = tonic_prost::ProstCodec::<
            crate::common_proto::SubscribeKvEventsRequest,
            KvEventBatch,
        >::default();
        tonic::client::Grpc::new(LiveEventsTransport(Arc::clone(&self.0)))
            .server_streaming(
                tonic::Request::new(crate::common_proto::SubscribeKvEventsRequest {
                    start_sequence_number: start_seq,
                    ..Default::default()
                }),
                path,
                codec,
            )
            .await
            .map(tonic::Response::into_inner)
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        unserved()
    }
}

#[async_trait]
impl EngineConnector for LiveEventsEngine {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_carrier_loads_to_none_fences_in_flight_push_after_roster_lookup() {
    use crate::{load::monitor::WorkerMonitor, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let engine = LiveEventsEngine::default();
    let host = Arc::new(RecordingHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let base_url = "grpc://127.0.0.1:80";
    let rank0 = engine.rank(base_url, 0, 2);
    let rank1 = engine.rank(base_url, 1, 2);
    for worker in [&rank0, &rank1] {
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(worker)).expect("register");
    }

    let opened = engine.0.opened.notified();
    tokio::pin!(opened);
    opened.as_mut().enable();
    collector
        .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
        .await;
    tokio::time::timeout(Duration::from_secs(5), opened)
        .await
        .expect("Events stream opened for rank 0");

    collector
        .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
        .await;
    let shared = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
    let (Some(active_id), None) = collector.slot_ids(&shared).await else {
        panic!("expected active Events slot");
    };

    let old_roster = {
        let handles = collector.worker_handles.lock().await;
        match handles.get(&shared) {
            Some(Slot::Active(sub)) => sub.roster.upgrade().expect("live roster").load_full(),
            _ => panic!("expected active Events slot"),
        }
    };
    assert_eq!(old_roster.all().len(), 2);

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    old_roster.pause_before_deliver(1, entered_tx, release_rx);

    engine.send_load(1, stalled_load.clone());
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("forward_record paused after loading old roster")
        .expect("entered channel open");

    collector.reconcile_worker(&rank1, |_| None).await;
    assert_eq!(
        collector.slot_ids(&shared).await,
        (Some(active_id), None),
        "non-carrier Loads -> None must keep rank 0's Events task active"
    );

    let rt1 = rank1.runtime_state().expect("runtime 1");
    assert!(!rt1.pushes_load_records());
    assert!(!rt1.engine_stalled());
    assert_eq!(rank1.stall_reason(), None);

    engine.send_load(
        0,
        EngineLoad {
            running_requests: 7,
            load_only: true,
            ..Default::default()
        },
    );
    let _ = release_tx.send(());

    wait_until(
        "Events task finished paused rank 1 push and delivered follow-up rank 0 push",
        || {
            monitor.flush_pushed_for_test();
            monitor
                .load_snapshot()
                .get(rank0.url())
                .is_some_and(|l| l.total_running_reqs() == 7)
        },
    )
    .await;
    monitor.flush_pushed_for_test();

    assert!(
        !rt1.pushes_load_records(),
        "in-flight push from old roster must not re-set pushes_load_records after non-carrier Loads -> None retirement"
    );
    assert!(
        !rt1.engine_stalled(),
        "in-flight push from old roster must not re-set engine_stalled after non-carrier Loads -> None retirement"
    );
    assert_eq!(
        rank1.stall_reason(),
        None,
        "in-flight push from old roster must not recreate Wedged veto after non-carrier Loads -> None retirement"
    );
    assert!(
        monitor.load_snapshot().get(rank1.url()).is_none(),
        "in-flight push from old roster must not recreate pushed load report after retirement"
    );
    assert!(
        !monitor.has_receipt(rank1.url(), 1),
        "in-flight push from old roster must not recreate pushed load receipt after retirement"
    );

    collector
        .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
        .await;
    engine.send_load(
        1,
        EngineLoad {
            running_requests: 3,
            load_only: true,
            ..Default::default()
        },
    );
    wait_until("re-joined rank 1 receives fresh load pushes", || {
        monitor.flush_pushed_for_test();
        monitor
            .load_snapshot()
            .get(rank1.url())
            .is_some_and(|l| l.total_running_reqs() == 3)
    })
    .await;

    let pre_retire_roster = {
        let handles = collector.worker_handles.lock().await;
        match handles.get(&shared) {
            Some(Slot::Active(sub)) => sub.roster.upgrade().expect("live roster").load_full(),
            _ => panic!("expected active Events slot"),
        }
    };
    let (entered2_tx, entered2_rx) = oneshot::channel();
    let (release2_tx, release2_rx) = sync_mpsc::channel();
    pre_retire_roster.pause_before_deliver(1, entered2_tx, release2_rx);
    engine.send_load(1, stalled_load);
    tokio::time::timeout(Duration::from_secs(5), entered2_rx)
        .await
        .expect("second push paused after roster lookup")
        .expect("entered2 channel open");

    collector.reconcile_worker(&rank1, |_| None).await;
    collector
        .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
        .await;
    engine.send_load(
        0,
        EngineLoad {
            running_requests: 9,
            load_only: true,
            ..Default::default()
        },
    );
    let _ = release2_tx.send(());

    wait_until(
        "rank 0 sentinel confirms paused pre-retirement rank 1 push finished",
        || {
            monitor.flush_pushed_for_test();
            monitor
                .load_snapshot()
                .get(rank0.url())
                .is_some_and(|l| l.total_running_reqs() == 9)
        },
    )
    .await;
    monitor.flush_pushed_for_test();

    assert!(
        !monitor.has_receipt(rank1.url(), 1),
        "stale pre-retirement push must not create a receipt after rank 1 rejoined"
    );
    assert!(
        monitor.load_snapshot().get(rank1.url()).is_none(),
        "stale pre-retirement push must not create a load report after rank 1 rejoined"
    );
    assert!(
        !rt1.pushes_load_records(),
        "stale pre-retirement push must not stamp pushes_load_records after rank 1 rejoined"
    );
    assert!(
        !rt1.engine_stalled(),
        "stale pre-retirement push must stay fenced even if rank 1 re-joins before it resumes"
    );
    assert_eq!(rank1.stall_reason(), None);

    engine.send_load(
        1,
        EngineLoad {
            running_requests: 4,
            load_only: true,
            ..Default::default()
        },
    );
    wait_until(
        "post-rejoin fresh clean batch reaches rank 1 on its new gate",
        || {
            monitor.flush_pushed_for_test();
            monitor
                .load_snapshot()
                .get(rank1.url())
                .is_some_and(|l| l.total_running_reqs() == 4)
        },
    )
    .await;
    assert!(!rt1.engine_stalled());
    assert_eq!(rank1.stall_reason(), None);

    collector.stop().await;
}

#[tokio::test]
async fn stop_during_shared_loads_to_events_upgrade_retires_unconnected_stalls_only() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, load::monitor::WorkerMonitor, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let poll_and_sweep = |worker: &Arc<dyn Worker>, rt: &Arc<WorkerRuntime>| {
        liveness::on_load_poll(worker, Some(rt), 0);
        liveness::sweep_with(
            worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
    };

    // Case 1: connected Loads rank 1 + stalled unfiled rank 0 upgrading to Events + stop()
    // before the spawned Events task runs.
    {
        let fed = FedEngine::default();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = "grpc://127.0.0.1:81";
        let rank0 = fed.rank(base, 0);
        let rank1 = fed.rank(base, 1);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        wait_until("connected Loads subscribed", || fed.calls() >= 1).await;
        fed.send_load(1, stalled_load.clone());
        let rt1 = rank1.runtime_state().expect("runtime 1");
        wait_until("connected Loads pushed fresh stall to rank 1", || {
            monitor.flush_pushed_for_test();
            rt1.engine_stalled()
        })
        .await;
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));

        monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt0 = rank0.runtime_state().expect("runtime 0");
        assert!(rt0.engine_stalled());
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old Loads task reached shutdown pause before lift_turn")
            .expect("entered channel open");

        let shared = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
        {
            let handles = collector.worker_handles.lock().await;
            assert!(matches!(handles.get(&shared), Some(Slot::Removing(_))));
            assert_eq!(handles.key_of(rank0.url()), Some(shared.as_str()));
            assert_eq!(handles.key_of(rank1.url()), Some(shared.as_str()));
        }

        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must drain Removing slot and wait for old Loads task"
        );
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() finished once old Loads task exited");

        assert!(
            !rt0.engine_stalled(),
            "stop() during shared Loads -> Events upgrade must retire rank 0's inherited engine_stalled"
        );
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(
            rank0.stall_reason(),
            None,
            "fallback polls must not preserve rank 0's Wedged veto after shutdown prevented upgrade restart"
        );
        assert!(
            rt1.engine_stalled(),
            "connected Loads rank 1's fresh engine_stalled must survive stop() during upgrade"
        );
        poll_and_sweep(&rank1, &rt1);
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    }

    // Case 2: unconnected Loads rank 1 (blocked in engine_connection) + stalled rank 0 upgrading
    // to Events + stop() retires both inherited stalls.
    {
        let blocking = Arc::new(BlockingConnectEngine::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = "grpc://127.0.0.1:82";
        let make_rank = |rank: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connector(Arc::clone(&blocking) as Arc<dyn EngineConnector>)
                    .dp_config(rank, 2)
                    .build(),
            )
        };
        let (rank0, rank1) = (make_rank(0), make_rank(1));
        for (rank, w) in [(0i32, &rank0), (1i32, &rank1)] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
            monitor.apply_pushed_load(w, rank, &stalled_load, Instant::now());
        }
        monitor.flush_pushed_for_test();
        let rt0 = rank0.runtime_state().expect("runtime 0");
        let rt1 = rank1.runtime_state().expect("runtime 1");
        assert!(rt0.engine_stalled() && rt1.engine_stalled());

        let entered_connect = blocking.entered.notified();
        tokio::pin!(entered_connect);
        entered_connect.as_mut().enable();
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_connect)
            .await
            .expect("unconnected Loads task entered engine_connection");

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("unconnected Loads task paused before lift_turn")
            .expect("entered channel open");

        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(stop.as_mut().poll(&mut cx).is_pending());
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() finished");

        for (worker, rt) in [(&rank0, &rt0), (&rank1, &rt1)] {
            assert!(
                !rt.engine_stalled(),
                "unconnected Loads -> Events upgrade prevented by stop() must retire inherited stall"
            );
            poll_and_sweep(worker, rt);
            assert_eq!(worker.stall_reason(), None);
        }
    }

    // Case 3: detached (slot-left or unregistered) and replaced upgrade workers must NOT have
    // newer stalls retired on stop().
    for (idx, mode) in ["unregistered", "replaced", "slot_detached"]
        .into_iter()
        .enumerate()
    {
        let fed = FedEngine::default();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = format!("grpc://127.0.0.1:{}", 83 + idx);
        let rank0 = fed.rank(&base, 0);
        let rank1 = fed.rank(&base, 1);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        wait_until("connected Loads subscribed", || fed.calls() >= 1).await;

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old Loads task paused before lift_turn")
            .expect("entered channel open");

        let mut cx = Context::from_waker(Waker::noop());
        let checked_worker = match mode {
            "replaced" => {
                let successor = fed.rank(&base, 0);
                assert!(successor.inherit_shared_state_from(&*rank0));
                successor.set_status(WorkerStatus::Ready);
                registry.register_or_replace(Arc::clone(&successor));
                monitor.apply_pushed_load(&successor, 0, &stalled_load, Instant::now());
                monitor.flush_pushed_for_test();
                successor
            }
            "slot_detached" => {
                let mut detach = Box::pin(collector.reconcile_worker(&rank0, |_| None));
                assert!(
                    detach.as_mut().poll(&mut cx).is_pending(),
                    "reconcile None must leave slot and park on Removing"
                );
                drop(detach);
                monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
                monitor.flush_pushed_for_test();
                Arc::clone(&rank0)
            }
            _ => {
                monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
                monitor.flush_pushed_for_test();
                registry.remove_by_url(rank0.url());
                Arc::clone(&rank0)
            }
        };
        let checked_rt = checked_worker.runtime_state().expect("checked runtime");
        assert!(checked_rt.engine_stalled());

        let mut stop = Box::pin(collector.stop());
        assert!(stop.as_mut().poll(&mut cx).is_pending());
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() finished");

        assert!(
            checked_rt.engine_stalled(),
            "stop() during upgrade must exclude detached or replaced workers (mode={mode})"
        );
    }

    // Case 4: Drop during shared Loads -> Events upgrade also retires rank 0's inherited stall.
    {
        let fed = FedEngine::default();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = "grpc://127.0.0.1:86";
        let rank0 = fed.rank(base, 0);
        let rank1 = fed.rank(base, 1);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        wait_until("connected Loads subscribed", || fed.calls() >= 1).await;

        monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt0 = rank0.runtime_state().expect("runtime 0");
        assert!(rt0.engine_stalled());
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old Loads task paused before lift_turn")
            .expect("entered channel open");

        drop(collector);
        let _ = release_tx.send(());

        assert!(
            !rt0.engine_stalled(),
            "Drop during shared Loads -> Events upgrade must retire rank 0's inherited engine_stalled"
        );
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(rank0.stall_reason(), None);
    }
}

#[tokio::test]
async fn cancelled_stop_followed_by_drop_or_second_stop_retires_upgrading_rank_stall() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, load::monitor::WorkerMonitor, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let poll_and_sweep = |worker: &Arc<dyn Worker>, rt: &Arc<WorkerRuntime>| {
        liveness::on_load_poll(worker, Some(rt), 0);
        liveness::sweep_with(
            worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
    };

    for (idx, follow_with_drop) in [true, false].into_iter().enumerate() {
        let fed = FedEngine::default();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = format!("grpc://127.0.0.1:{}", 87 + idx);
        let rank0 = fed.rank(&base, 0);
        let rank1 = fed.rank(&base, 1);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        wait_until("connected Loads subscribed", || fed.calls() >= 1).await;
        fed.send_load(1, stalled_load.clone());
        let rt1 = rank1.runtime_state().expect("runtime 1");
        wait_until("connected Loads pushed fresh stall to rank 1", || {
            monitor.flush_pushed_for_test();
            rt1.engine_stalled()
        })
        .await;
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));

        monitor.apply_pushed_load(&rank0, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt0 = rank0.runtime_state().expect("runtime 0");
        assert!(rt0.engine_stalled());
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old Loads task paused before lift_turn")
            .expect("entered channel open");

        let mut cx = Context::from_waker(Waker::noop());
        let mut first_stop = Box::pin(collector.stop());
        assert!(
            first_stop.as_mut().poll(&mut cx).is_pending(),
            "first stop() drains membership and parks on Removing reservation"
        );
        drop(first_stop);

        if follow_with_drop {
            drop(collector);
            let _ = release_tx.send(());
        } else {
            let mut second_stop = Box::pin(collector.stop());
            assert!(
                second_stop.as_mut().poll(&mut cx).is_pending(),
                "second stop() must preserve saved drained_members while awaiting Removing"
            );
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), second_stop)
                .await
                .expect("second stop() finishes once old Loads task exits");
        }

        assert!(
            !rt0.engine_stalled(),
            "cancelled stop() followed by {} must still retire rank 0's inherited engine_stalled",
            if follow_with_drop {
                "Drop"
            } else {
                "second stop()"
            }
        );
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(rank0.stall_reason(), None);
        assert!(
            rt1.engine_stalled(),
            "connected Loads rank 1's fresh stall must survive cancelled stop()"
        );
        poll_and_sweep(&rank1, &rt1);
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    }
}

fn run_events_resync_purge_case(url_base: &str, drop_collector: bool) {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    type RemoveGate = (oneshot::Sender<()>, sync_mpsc::Receiver<()>);
    struct ResyncPurgeSink {
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
        newcomer_url: String,
    }
    impl KvEventSink for ResyncPurgeSink {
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
        fn removed_count(&self, (): ()) -> usize {
            let Some((entered, release)) = self.gate.lock().take() else {
                return 1;
            };
            let _ = entered.send(());
            let _ = release.recv();
            metrics::with_local_recorder(&*self.recorder, || {
                metrics::gauge!("smg_kv_index_blocks", "worker" => self.newcomer_url.clone())
                    .set(0.0);
                metrics::gauge!(
                    "smg_kv_event_degraded_ranks",
                    "worker" => self.newcomer_url.clone()
                )
                .set(0.0);
            });
            2
        }
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }
    struct ResyncPurgeHost {
        sink: Arc<ResyncPurgeSink>,
        newcomer_url: String,
    }
    impl KvEventHost for ResyncPurgeHost {
        type Sink = ResyncPurgeSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn enroll_member_checked(
            &self,
            _: &str,
            worker: &Arc<dyn Worker>,
            _: &str,
        ) -> MemberEnroll {
            if worker.url() == self.newcomer_url {
                MemberEnroll::Resync
            } else {
                MemberEnroll::Attached
            }
        }
        fn open(
            &self,
            (): (),
            _: &Arc<dyn Worker>,
            _: &str,
        ) -> Option<KvEventFeed<ResyncPurgeSink>> {
            Some((Arc::clone(&self.sink), ()))
        }
        fn model_left(&self, _: &str) {}
    }

    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let rank0 = engine.rank_worker(url_base, 0, 4);
            let rank1 = engine.rank_worker(url_base, 1, 4);
            let rank1_url = rank1.url().to_string();
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let host = Arc::new(ResyncPurgeHost {
                sink: Arc::new(ResyncPurgeSink {
                    gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
                    recorder: Arc::clone(&recorder),
                    newcomer_url: rank1_url.clone(),
                }),
                newcomer_url: rank1_url.clone(),
            });
            let collector = KvEventCollector::new(host);
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");

            let listed = || {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{rank1_url}\"")))
            };

            collector
                .on_worker_added(&rank0, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");

            collector
                .on_worker_added(&rank1, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("resync removal reached removed_count gate")
                .expect("gate sender alive");

            {
                let handles = collector.worker_handles.lock().await;
                let Some(Slot::Removing(res)) = handles.get(url_base) else {
                    panic!("expected Removing reservation during Events resync");
                };
                let old_roster = res._retained.as_ref().expect("old Events roster retained");
                assert!(
                    old_roster.all().iter().all(|w| w.url() != rank1_url),
                    "resync must not expose newcomer to old-stream deliveries"
                );
            }

            let witness1 = Arc::downgrade(&rank1);
            registry.remove_by_url(&rank1_url);
            drop(rank1);

            if drop_collector {
                drop(collector);
                series.run_upkeep();
                assert!(
                    witness1.strong_count() > 0 && series.is_retired(&rank1_url),
                    "dropping collector during Events resync must keep newcomer retained through sink purge"
                );
                release_tx.send(()).expect("release removed_count gate");
                wait_until(
                    "newcomer handle released after dropped-collector sink purge",
                    || witness1.strong_count() == 0,
                )
                .await;
                series.run_upkeep();
                assert!(!series.is_retired(&rank1_url));
                assert!(
                    !listed(),
                    "resync removed_count purge after collector drop must not recreate metric series for removed newcomer"
                );
                return;
            }

            series.run_upkeep();
            assert!(
                witness1.strong_count() > 0 && series.is_retired(&rank1_url),
                "Events resync reservation must strongly retain newcomer through sink purge"
            );

            release_tx.send(()).expect("release removed_count gate");
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
                .await
                .expect("carrier respawns after resync purge");
            assert!(
                !listed(),
                "resync removed_count purge must not recreate metric series for removed newcomer"
            );
            wait_until("newcomer handle released after resync lift", || {
                witness1.strong_count() == 0
            })
            .await;
            series.run_upkeep();
            assert!(!series.is_retired(&rank1_url));
            collector.stop().await;
            assert!(
                !listed(),
                "successor shutdown must not recreate metric series for removed newcomer"
            );
        });
    });
}

#[test]
fn events_resync_retains_newcomer_through_sink_purge_without_old_stream_delivery() {
    run_events_resync_purge_case("grpc://resync-purge-retain:9000", false);
}

#[test]
fn dropping_collector_during_events_resync_retains_newcomer_through_sink_purge() {
    run_events_resync_purge_case("grpc://resync-purge-drop:9000", true);
}

#[test]
fn events_member_join_initializes_degraded_gauge_before_enrollment() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    struct DegradingEnrollHost {
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
        target_url: String,
    }
    impl KvEventHost for DegradingEnrollHost {
        type Sink = NullSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn enroll_member_checked(
            &self,
            _: &str,
            worker: &Arc<dyn Worker>,
            _: &str,
        ) -> MemberEnroll {
            if worker.url() == self.target_url {
                metrics::with_local_recorder(&*self.recorder, || {
                    Metrics::set_kv_event_degraded_ranks(worker.url(), 1);
                });
            }
            MemberEnroll::Attached
        }
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            Some((Arc::new(NullSink), ()))
        }
        fn model_left(&self, _: &str) {}
    }

    const URL_BASE: &str = "grpc://degraded-before-enroll:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine = ScriptedEngine::new(Script::Open);
            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank1_url = rank1.url().to_string();
            let host = Arc::new(DegradingEnrollHost {
                recorder: Arc::clone(&recorder),
                target_url: rank1_url.clone(),
            });
            let collector = KvEventCollector::new(host);
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);
            registry.register(Arc::clone(&rank0)).expect("register r0");
            registry.register(Arc::clone(&rank1)).expect("register r1");

            collector
                .on_worker_added(&rank0, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("carrier subscribes");

            collector
                .on_worker_added(&rank1, SubscriptionKind::Events)
                .await;

            let mut rendered = String::new();
            series.render_into(&mut rendered);
            let expected = format!("smg_kv_event_degraded_ranks{{worker=\"{rank1_url}\"}} 1");
            assert!(
                rendered.lines().any(|line| line == expected),
                "degraded gauge set right after enrollment must not be reset to 0; got:\n{}",
                rendered
                    .lines()
                    .filter(
                        |l| l.starts_with("smg_kv_event_degraded_ranks") && l.contains(&rank1_url)
                    )
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            collector.stop().await;
        });
    });
}

type TakeResyncGate = (usize, oneshot::Sender<()>, sync_mpsc::Receiver<()>);

struct InPlaceResyncSink {
    seen_ranks: parking_lot::Mutex<HashSet<u16>>,
    resync_tx: watch::Sender<u64>,
    resync_applied: AtomicU64,
    take_calls: AtomicUsize,
    take_gate: parking_lot::Mutex<Option<TakeResyncGate>>,
}

impl Default for InPlaceResyncSink {
    fn default() -> Self {
        Self {
            seen_ranks: parking_lot::Mutex::default(),
            resync_tx: watch::channel(0).0,
            resync_applied: AtomicU64::new(0),
            take_calls: AtomicUsize::new(0),
            take_gate: parking_lot::Mutex::new(None),
        }
    }
}

impl InPlaceResyncSink {
    fn seen(&self, rank: u16) -> bool {
        self.seen_ranks.lock().contains(&rank)
    }

    fn arm_take_gate(
        &self,
        call: usize,
        entered: oneshot::Sender<()>,
        release: sync_mpsc::Receiver<()>,
    ) {
        *self.take_gate.lock() = Some((call, entered, release));
    }
}

impl KvEventSink for InPlaceResyncSink {
    type Batch = KvEventBatch;
    type Id = ();

    fn admit(&self, (): (), rank: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
        self.seen_ranks.lock().insert(rank);
        BatchOutcome::Applied
    }

    fn reconnected(&self, (): ()) {}
    fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

    fn take_resync(&self, (): ()) -> Option<ResyncWatch> {
        let call = self.take_calls.fetch_add(1, Ordering::SeqCst) + 1;
        let gate = {
            let mut slot = self.take_gate.lock();
            slot.as_ref()
                .is_some_and(|(target, _, _)| *target == call)
                .then(|| slot.take())
                .flatten()
        };
        if let Some((_, entered, release)) = gate {
            let _ = entered.send(());
            let _ = release.recv();
        }
        let requested = *self.resync_tx.borrow();
        let applied = self.resync_applied.swap(requested, Ordering::SeqCst);
        Some(ResyncWatch {
            changes: self.resync_tx.subscribe(),
            applied: requested,
            resynced: applied != requested,
        })
    }

    fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
        None
    }

    fn removed(&self, (): ()) {}
    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
    fn set_block_size(&self, _: &str, _: u32) {}
}

#[derive(Default)]
struct InPlaceResyncHost {
    sink: Arc<InPlaceResyncSink>,
}

impl KvEventHost for InPlaceResyncHost {
    type Sink = InPlaceResyncSink;
    type Ticket = ();

    fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

    fn enroll_member_checked(&self, _: &str, worker: &Arc<dyn Worker>, _: &str) -> MemberEnroll {
        if let Some(rank) = worker.dp_rank().and_then(|r| u16::try_from(r).ok()) {
            if self.sink.seen(rank) {
                self.sink
                    .resync_tx
                    .send_modify(|rev| *rev = rev.wrapping_add(1));
            }
        }
        MemberEnroll::Attached
    }

    fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<InPlaceResyncSink>> {
        Some((Arc::clone(&self.sink), ()))
    }

    fn model_left(&self, _: &str) {}
}

struct RecordingMonitorSink<G: Generation> {
    monitor: Arc<WorkerMonitor<G>>,
    connected: parking_lot::Mutex<Vec<String>>,
}

impl<G: Generation> RecordingMonitorSink<G> {
    fn new(monitor: Arc<WorkerMonitor<G>>) -> Self {
        Self {
            monitor,
            connected: parking_lot::Mutex::default(),
        }
    }

    fn connected_count(&self, url: &str) -> usize {
        self.connected
            .lock()
            .iter()
            .filter(|u| u.as_str() == url)
            .count()
    }
}

impl<G: Generation> PushedLoadSink for RecordingMonitorSink<G> {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
    ) {
        self.monitor
            .apply_pushed_load(worker, dp_rank, record, received_at);
    }

    fn push_load_sent_by(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
        sent_by: Instant,
    ) {
        self.monitor
            .apply_pushed_load_sent_by(worker, dp_rank, record, received_at, sent_by);
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        self.connected.lock().push(worker.url().to_string());
        self.monitor.reset_pushed_verification(worker);
    }

    fn stream_retired(&self, worker: &Arc<dyn Worker>) {
        self.monitor.retire_pushed_loads(worker);
    }

    fn stream_retired_if(&self, worker: &Arc<dyn Worker>, expected_seq: Option<u64>) {
        self.monitor.retire_pushed_loads_if(worker, expected_seq);
    }
}

#[tokio::test(start_paused = true)]
async fn stop_during_backoff_in_place_resync_retires_unconnected_rank_only() {
    use crate::{health::liveness, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    let poll_and_sweep = |worker: &Arc<dyn Worker>, rt: &Arc<WorkerRuntime>| {
        liveness::on_load_poll(worker, Some(rt), 0);
        liveness::sweep_with(
            worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
    };

    for (idx, use_drop) in [false, true].into_iter().enumerate() {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(InPlaceResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = format!("grpc://127.0.0.1:{}", 120 + idx);
        let rank0 = engine.rank(&base, 0, 2);
        let rank1 = engine.rank(&base, 1, 2);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        wait_until("rank 0 subscribed", || engine.opened_count() >= 1).await;
        engine.send_load(0, stalled_load.clone());
        let rt0 = rank0.runtime_state().expect("rt0");
        wait_until("rank 0 received fresh Wedged stall", || {
            monitor.flush_pushed_for_test();
            rt0.engine_stalled()
        })
        .await;
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));

        engine.send_kv_batch(1, 1);
        wait_until("stream observed rank 1", || host.sink.seen(1)).await;

        engine.close_streams();
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(
            engine.opened_count(),
            1,
            "stream must remain in backoff before reconnect"
        );

        monitor.apply_pushed_load(&rank1, 1, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("rt1");
        assert!(rt1.engine_stalled() && rank1.stall_reason() == Some(StallReason::Wedged));

        collector
            .on_worker_added(&rank1, SubscriptionKind::Events)
            .await;
        assert_eq!(
            *host.sink.resync_tx.borrow(),
            1,
            "seen rank 1 must trigger in-place resync while returning Attached"
        );
        {
            let handles = collector.worker_handles.lock().await;
            assert!(
                matches!(handles.get(&base), Some(Slot::Active(_))),
                "in-place resync keeps slot Active (no pending_upgrade)"
            );
        }
        assert_eq!(engine.opened_count(), 1);

        if use_drop {
            drop(collector);
        } else {
            collector.stop().await;
            collector
                .retire_unstarted_stalls_async(&[Arc::clone(&rank0), Arc::clone(&rank1)])
                .await;
        }

        assert!(
            !rt1.engine_stalled(),
            "unconnected rank 1 enrolled during backoff must retire inherited stall (drop={use_drop})"
        );
        poll_and_sweep(&rank1, &rt1);
        assert_eq!(
            rank1.stall_reason(),
            None,
            "fallback polls must not preserve rank 1's inherited Wedged veto (drop={use_drop})"
        );
        assert!(
            rt0.engine_stalled(),
            "connected rank 0's Wedged stall must survive shutdown (drop={use_drop})"
        );
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    }

    {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(InPlaceResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let sink = Arc::new(RecordingMonitorSink::new(Arc::clone(&monitor)));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let base = "grpc://127.0.0.1:122";
        let rank0 = engine.rank(base, 0, 2);
        let rank1 = engine.rank(base, 1, 2);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        wait_until("rank 0 subscribed", || engine.opened_count() >= 1).await;
        engine.send_load(0, stalled_load.clone());
        let rt0 = rank0.runtime_state().expect("rt0");
        wait_until("rank 0 stalled", || {
            monitor.flush_pushed_for_test();
            rt0.engine_stalled()
        })
        .await;
        engine.send_kv_batch(1, 1);
        wait_until("rank 1 observed", || host.sink.seen(1)).await;

        engine.close_streams();
        tokio::time::sleep(Duration::from_millis(10)).await;
        monitor.apply_pushed_load(&rank1, 1, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("rt1");
        collector
            .on_worker_added(&rank1, SubscriptionKind::Events)
            .await;

        tokio::time::advance(Duration::from_millis(200)).await;
        wait_until("reconnected with rank 1", || {
            engine.opened_count() >= 2 && sink.connected_count(rank1.url()) >= 1
        })
        .await;

        collector.stop().await;
        for (worker, rt) in [(&rank0, &rt0), (&rank1, &rt1)] {
            assert!(rt.engine_stalled(), "reconnected rank must keep stall");
            poll_and_sweep(worker, rt);
            assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        }
    }

    {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(InPlaceResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = "grpc://127.0.0.1:123";
        let rank0 = engine.rank(base, 0, 2);
        let rank1 = engine.rank(base, 1, 2);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        wait_until("rank 0 open", || engine.opened_count() >= 1).await;
        collector
            .on_worker_added(&rank1, SubscriptionKind::Events)
            .await;
        assert_eq!(
            engine.opened_count(),
            1,
            "unseen rank 1 stays on the open stream without reconnect"
        );

        engine.send_load(1, stalled_load);
        let rt1 = rank1.runtime_state().expect("rt1");
        wait_until("rank 1 received fresh stall on open stream", || {
            monitor.flush_pushed_for_test();
            rt1.engine_stalled()
        })
        .await;
        collector.stop().await;
        assert!(
            rt1.engine_stalled(),
            "fresh stall delivered on already-open stream must survive stop()"
        );
        poll_and_sweep(&rank1, &rt1);
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_place_resync_reconnect_waits_for_roster_publication() {
    use crate::test_support::LoadReaders;

    struct ReleaseOnDrop(Option<sync_mpsc::Sender<()>>);
    impl ReleaseOnDrop {
        fn release(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.release();
        }
    }

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(InPlaceResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let sink = Arc::new(RecordingMonitorSink::new(Arc::clone(&monitor)));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let base = "grpc://127.0.0.1:124";
        let rank0 = engine.rank(base, 0, 2);
        let rank1 = engine.rank(base, 1, 2);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        wait_until("stream #1 open", || {
            engine.opened_count() >= 1 && sink.connected_count(rank0.url()) >= 1
        })
        .await;

        engine.send_kv_batch(1, 1);
        wait_until("rank 1 seen", || host.sink.seen(1)).await;

        let (enrolled_tx, enrolled_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let mut guard = ReleaseOnDrop(Some(release_tx));
        *collector.before_roster_store.lock() = Some(Box::new(move || {
            tokio::task::block_in_place(|| {
                let _ = enrolled_tx.send(());
                let _ = release_rx.recv();
            });
        }));

        #[expect(
            clippy::disallowed_methods,
            reason = "test enrollment task awaited before test exit"
        )]
        let add_rank1 = tokio::spawn({
            let collector = Arc::clone(&collector);
            let rank1 = Arc::clone(&rank1);
            async move {
                collector
                    .on_worker_added(&rank1, SubscriptionKind::Events)
                    .await;
            }
        });

        tokio::time::timeout(Duration::from_secs(5), enrolled_rx)
            .await
            .expect("enroll_member_checked completed and paused before roster.store")
            .expect("enrolled sender alive");
        assert_eq!(*host.sink.resync_tx.borrow(), 1);

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            engine.opened_count(),
            1,
            "reader must not reconnect on in-place resync before newcomer is visible in sub.roster"
        );

        guard.release();
        tokio::time::timeout(Duration::from_secs(5), add_rank1)
            .await
            .expect("on_worker_added finished")
            .expect("on_worker_added task ok");

        wait_until(
            "stream #2 reconnected and reset rank 1 verification",
            || engine.opened_count() >= 2 && sink.connected_count(rank1.url()) >= 1,
        )
        .await;

        engine.send_load(1, stalled_load.clone());
        let rt1 = rank1.runtime_state().expect("rt1");
        wait_until(
            "rank 1 received first load/stall report after resync",
            || {
                monitor.flush_pushed_for_test();
                rt1.engine_stalled()
            },
        )
        .await;
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
        collector.stop().await;
    }

    {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(InPlaceResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let sink = Arc::new(RecordingMonitorSink::new(Arc::clone(&monitor)));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let base = "grpc://127.0.0.1:125";
        let rank0 = engine.rank(base, 0, 2);
        let rank1 = engine.rank(base, 1, 2);
        for w in [&rank0, &rank1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        wait_until("stream #1 open", || engine.opened_count() >= 1).await;
        engine.send_kv_batch(1, 1);
        wait_until("rank 1 seen", || host.sink.seen(1)).await;

        let (take_entered_tx, take_entered_rx) = oneshot::channel();
        let (take_release_tx, take_release_rx) = sync_mpsc::channel();
        let mut take_guard = ReleaseOnDrop(Some(take_release_tx));
        host.sink.arm_take_gate(2, take_entered_tx, take_release_rx);
        engine.close_streams();
        tokio::time::timeout(Duration::from_secs(5), take_entered_rx)
            .await
            .expect("reader entered take_resync #2 after backoff")
            .expect("take_entered sender alive");

        let (enrolled_tx, enrolled_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let mut store_guard = ReleaseOnDrop(Some(release_tx));
        *collector.before_roster_store.lock() = Some(Box::new(move || {
            tokio::task::block_in_place(|| {
                let _ = enrolled_tx.send(());
                let _ = release_rx.recv();
            });
        }));

        #[expect(
            clippy::disallowed_methods,
            reason = "test enrollment task awaited before test exit"
        )]
        let add_rank1 = tokio::spawn({
            let collector = Arc::clone(&collector);
            let rank1 = Arc::clone(&rank1);
            async move {
                collector
                    .on_worker_added(&rank1, SubscriptionKind::Events)
                    .await;
            }
        });

        tokio::time::timeout(Duration::from_secs(5), enrolled_rx)
            .await
            .expect("enroll_member_checked paused before roster.store")
            .expect("enrolled sender alive");
        take_guard.release();

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            engine.opened_count(),
            1,
            "concurrent reconnect after take_resync must wait for roster publication"
        );

        store_guard.release();
        tokio::time::timeout(Duration::from_secs(5), add_rank1)
            .await
            .expect("on_worker_added finished")
            .expect("on_worker_added task ok");

        wait_until(
            "stream #2 reconnected and reset rank 1 verification",
            || engine.opened_count() >= 2 && sink.connected_count(rank1.url()) >= 1,
        )
        .await;

        engine.send_load(1, stalled_load);
        let rt1 = rank1.runtime_state().expect("rt1");
        wait_until(
            "rank 1 received first load/stall report after reconnect",
            || {
                monitor.flush_pushed_for_test();
                rt1.engine_stalled()
            },
        )
        .await;
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
        collector.stop().await;
    }
}

#[tokio::test]
async fn same_url_events_replacement_resync_restart_retires_stall_on_stop() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, test_support::LoadReaders};

    #[derive(Default)]
    struct SwapResyncHost {
        sink: Arc<InPlaceResyncSink>,
        resync_next: AtomicBool,
    }

    impl KvEventHost for SwapResyncHost {
        type Sink = InPlaceResyncSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn enroll_member_checked(&self, _: &str, _: &Arc<dyn Worker>, _: &str) -> MemberEnroll {
            if self.resync_next.load(Ordering::SeqCst) {
                MemberEnroll::Resync
            } else {
                MemberEnroll::Attached
            }
        }

        fn open(
            &self,
            (): (),
            _: &Arc<dyn Worker>,
            _: &str,
        ) -> Option<KvEventFeed<InPlaceResyncSink>> {
            Some((Arc::clone(&self.sink), ()))
        }

        fn model_left(&self, _: &str) {}
    }

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    let poll_and_sweep = |worker: &Arc<dyn Worker>, rt: &Arc<WorkerRuntime>| {
        liveness::on_load_poll(worker, Some(rt), 0);
        liveness::sweep_with(
            worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
    };

    // Case 1: same-URL non-carrier Events replacement whose enrollment returns `Resync` must
    // stay unconnected through `Removing` so `stop()`/`Drop` retires its inherited stall while
    // preserving the connected carrier's `Wedged` veto.
    for (idx, use_drop) in [false, true].into_iter().enumerate() {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(SwapResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = format!("grpc://127.0.0.1:{}", 130 + idx);
        let rank0 = engine.rank(&base, 0, 2);
        let rank1_old = engine.rank(&base, 1, 2);
        for w in [&rank0, &rank1_old] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        collector
            .on_worker_added(&rank1_old, SubscriptionKind::Events)
            .await;
        wait_until("initial Events stream subscribed", || {
            engine.opened_count() >= 1
        })
        .await;
        engine.send_load(0, stalled_load.clone());
        engine.send_load(1, stalled_load.clone());
        let rt0 = rank0.runtime_state().expect("rt0");
        let rt1_old = rank1_old.runtime_state().expect("rt1_old");
        wait_until("carrier and rank 1 received connected stalls", || {
            monitor.flush_pushed_for_test();
            rt0.engine_stalled() && rt1_old.engine_stalled()
        })
        .await;
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
        assert_eq!(rank1_old.stall_reason(), Some(StallReason::Wedged));

        let rank1_new = engine.rank(&base, 1, 2);
        rank1_new.set_status(WorkerStatus::Ready);
        registry.remove_by_url(rank1_old.url());
        registry
            .register(Arc::clone(&rank1_new))
            .expect("register replacement");
        monitor.apply_pushed_load(&rank1_new, 1, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1_new = rank1_new.runtime_state().expect("rt1_new");
        assert!(rt1_new.engine_stalled() && rank1_new.stall_reason() == Some(StallReason::Wedged));

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
        host.resync_next.store(true, Ordering::SeqCst);

        collector
            .on_worker_added(&rank1_new, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old Events task paused before lift_turn")
            .expect("entered channel open");
        let mut old_done = {
            let handles = collector.worker_handles.lock().await;
            match handles.get(&base) {
                Some(Slot::Removing(res)) => res.done.clone(),
                _ => panic!("Resync replacement must transition slot to Removing"),
            }
        };

        if use_drop {
            drop(collector);
            let _ = release_tx.send(());
            assert!(
                tokio::time::timeout(Duration::from_secs(5), old_done.changed())
                    .await
                    .expect("released old Events task finished after Drop")
                    .is_err(),
                "done watch closes when the released old Events task finishes"
            );
        } else {
            let mut cx = Context::from_waker(Waker::noop());
            let mut stop = Box::pin(collector.stop());
            assert!(
                stop.as_mut().poll(&mut cx).is_pending(),
                "stop() must drain Removing slot and wait for old Events task"
            );
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), stop)
                .await
                .expect("stop() finished once old Events task exited");
        }

        assert!(
            !rt1_new.engine_stalled(),
            "same-URL Events replacement requiring Resync restart must retire inherited stall (drop={use_drop})"
        );
        poll_and_sweep(&rank1_new, &rt1_new);
        assert_eq!(
            rank1_new.stall_reason(),
            None,
            "fallback polls must not preserve replacement's Wedged veto after Resync restart cancelled (drop={use_drop})"
        );
        assert!(
            rt0.engine_stalled(),
            "connected carrier rank 0 must keep its Wedged stall (drop={use_drop})"
        );
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    }

    // Case 2: control — same-URL non-carrier Events replacement returning `Attached` continues
    // the existing connected reader and preserves connectivity across `stop()`.
    {
        let engine = LiveEventsEngine::default();
        let host = Arc::new(SwapResyncHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base = "grpc://127.0.0.1:132";
        let rank0 = engine.rank(base, 0, 2);
        let rank1_old = engine.rank(base, 1, 2);
        for w in [&rank0, &rank1_old] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }

        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        collector
            .on_worker_added(&rank1_old, SubscriptionKind::Events)
            .await;
        wait_until("initial Events stream subscribed", || {
            engine.opened_count() >= 1
        })
        .await;
        engine.send_load(0, stalled_load.clone());
        engine.send_load(1, stalled_load.clone());
        let rt0 = rank0.runtime_state().expect("rt0");
        let rt1_old = rank1_old.runtime_state().expect("rt1_old");
        wait_until("carrier and rank 1 connected", || {
            monitor.flush_pushed_for_test();
            rt0.engine_stalled() && rt1_old.engine_stalled()
        })
        .await;

        let rank1_new = engine.rank(base, 1, 2);
        rank1_new.set_status(WorkerStatus::Ready);
        registry.remove_by_url(rank1_old.url());
        registry
            .register(Arc::clone(&rank1_new))
            .expect("register replacement");
        monitor.apply_pushed_load(&rank1_new, 1, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1_new = rank1_new.runtime_state().expect("rt1_new");

        collector
            .on_worker_added(&rank1_new, SubscriptionKind::Events)
            .await;
        assert!(
            matches!(
                collector.worker_handles.lock().await.get(base),
                Some(Slot::Active(_))
            ),
            "Attached replacement must keep existing Events reader Active"
        );
        assert_eq!(engine.opened_count(), 1);

        collector.stop().await;
        assert!(
            rt1_new.engine_stalled(),
            "in-place Attached replacement on a connected Events reader must keep its stall across stop()"
        );
        poll_and_sweep(&rank1_new, &rt1_new);
        assert_eq!(rank1_new.stall_reason(), Some(StallReason::Wedged));
        assert!(rt0.engine_stalled());
        poll_and_sweep(&rank0, &rt0);
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
    }
}

/// Rank 2's `Attached` same-URL replacement on the respawn behind rank 0's removal, racing that
/// respawn's connect turn. With `real_reader` the reader subscribes while the replacement's
/// `join` waits to close the replaced gate; otherwise the reader's turn runs in its place,
/// behind that close and right ahead of the roster publish.
async fn attached_replacement_racing_reader_connect(real_reader: bool) {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::{health::liveness, test_support::LoadReaders};

    let stalled_load = EngineLoad {
        running_requests: 1,
        load_only: true,
        engine_silence_ms: Some(120_000),
        engine_reports_steps: Some(true),
        ..Default::default()
    };

    let engine = LiveEventsEngine::default();
    let host = Arc::new(InPlaceResyncHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let sink = Arc::new(RecordingMonitorSink::new(Arc::clone(&monitor)));
    let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let base = format!("grpc://127.0.0.1:{}", 133 + usize::from(real_reader));
    let rank0 = engine.rank(&base, 0, 3);
    let rank1 = engine.rank(&base, 1, 3);
    let rank2_old = engine.rank(&base, 2, 3);
    for w in [&rank0, &rank1, &rank2_old] {
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(w)).expect("register");
        collector.on_worker_added(w, SubscriptionKind::Events).await;
    }
    wait_until("first Events stream subscribed", || {
        engine.opened_count() >= 1
    })
    .await;
    engine.send_load(2, stalled_load.clone());
    let rt2_old = rank2_old.runtime_state().expect("rt2_old");
    wait_until("first stream delivered rank 2's stall", || {
        monitor.flush_pushed_for_test();
        rt2_old.engine_stalled()
    })
    .await;

    // The respawn behind the carrier's removal parks its reader ahead of its subscribe.
    let (parked_tx, parked_rx) = oneshot::channel();
    let (subscribe_tx, subscribe_rx) = sync_mpsc::channel();
    host.sink.arm_take_gate(2, parked_tx, subscribe_rx);
    registry.remove_by_url(rank0.url());
    collector.on_worker_removed(rank0.url()).await;
    tokio::time::timeout(Duration::from_secs(5), parked_rx)
        .await
        .expect("restarted reader parked ahead of its subscribe")
        .expect("parked sender alive");

    let rank2_new = engine.rank(&base, 2, 3);
    rank2_new.set_status(WorkerStatus::Ready);
    registry.remove_by_url(rank2_old.url());
    registry
        .register(Arc::clone(&rank2_new))
        .expect("register replacement");
    monitor.apply_pushed_load(&rank2_new, 2, &stalled_load, Instant::now());
    monitor.flush_pushed_for_test();
    let rt2_new = rank2_new.runtime_state().expect("rt2_new");
    assert!(rt2_new.engine_stalled() && rank2_new.stall_reason() == Some(StallReason::Wedged));

    let (old_gate, reader_roster) = {
        let handles = collector.worker_handles.lock().await;
        let old = handles
            .member(&base, rank2_old.url())
            .expect("rank 2 is filed under the engine");
        assert!(
            !old.connected.load(Ordering::SeqCst),
            "the respawn starts rank 2 unconnected"
        );
        let Some(Slot::Active(sub)) = handles.get(&base) else {
            panic!("the respawn holds the engine's slot");
        };
        (Arc::clone(&old.live), sub.roster.clone())
    };

    if real_reader {
        // A reader of the replaced gate parks the replacement's `join` ahead of its close.
        let (held_tx, held_rx) = oneshot::channel();
        let (close_tx, close_rx) = sync_mpsc::channel::<()>();
        let holder = std::thread::spawn({
            let gate = Arc::clone(&old_gate);
            move || {
                let _open = gate.read();
                let _ = held_tx.send(());
                let _ = close_rx.recv();
            }
        });
        held_rx.await.expect("gate holder started");
        #[expect(
            clippy::disallowed_methods,
            reason = "test replacement task awaited before test exit"
        )]
        let replace = tokio::spawn({
            let (collector, rank2_new) = (Arc::clone(&collector), Arc::clone(&rank2_new));
            async move {
                collector
                    .on_worker_added(&rank2_new, SubscriptionKind::Events)
                    .await;
            }
        });
        wait_until("replacement waits to close the replaced gate", || {
            old_gate.try_read().is_none()
        })
        .await;
        let connects = sink.connected_count(rank1.url());
        let _ = subscribe_tx.send(());
        // In its connect turn, where a reader that read the closing gate would park, or past it.
        wait_until("restarted reader reached its connect turn", || {
            collector.avail_lock.is_locked() || sink.connected_count(rank1.url()) > connects
        })
        .await;
        let _ = close_tx.send(());
        holder.join().expect("gate holder exits");
        tokio::time::timeout(Duration::from_secs(5), replace)
            .await
            .expect("replacement finished")
            .expect("replacement task ok");
    } else {
        // The reader's connect turn in its place: the replaced gate is closed, the roster not
        // yet published.
        *collector.before_roster_store.lock() = Some(Box::new(move || {
            let roster = reader_roster
                .upgrade()
                .expect("the reader holds its roster");
            roster.load().mark_connected();
        }));
        collector
            .on_worker_added(&rank2_new, SubscriptionKind::Events)
            .await;
    }
    assert!(
        matches!(
            collector.worker_handles.lock().await.get(&base),
            Some(Slot::Active(_))
        ),
        "Attached replacement must keep the restarted reader"
    );

    if real_reader {
        collector.stop().await;
    } else {
        // Its reader never subscribes: it leaves its park into the stop's shutdown.
        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() waits for the parked reader"
        );
        let _ = subscribe_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() finished once the reader left its park");
    }
    assert_eq!(engine.opened_count(), 1 + usize::from(real_reader));

    assert!(
        rt2_new.engine_stalled(),
        "an Attached replacement whose reader connected ahead of its roster publish must keep its stall across stop() (real_reader={real_reader})"
    );
    liveness::on_load_poll(&rank2_new, Some(&rt2_new), 0);
    liveness::sweep_with(
        &rank2_new,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(60),
    );
    assert_eq!(rank2_new.stall_reason(), Some(StallReason::Wedged));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn attached_replacement_keeps_stall_when_reader_connects_during_its_join() {
    attached_replacement_racing_reader_connect(true).await;
}

#[tokio::test]
async fn attached_replacement_keeps_stall_when_reader_connects_ahead_of_roster_publish() {
    attached_replacement_racing_reader_connect(false).await;
}

#[derive(Default)]
struct LoadAndConnectSink {
    connected: parking_lot::Mutex<Vec<usize>>,
    records: parking_lot::Mutex<Vec<(usize, i32, u32)>>,
    changed: tokio::sync::Notify,
}

impl LoadAndConnectSink {
    fn clear(&self) {
        self.connected.lock().clear();
        self.records.lock().clear();
    }

    async fn wait_for(&self, what: &str, mut pred: impl FnMut() -> bool) {
        let fut = async {
            loop {
                let notified = self.changed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if pred() {
                    return;
                }
                notified.await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), fut)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
    }
}

impl PushedLoadSink for LoadAndConnectSink {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        _received_at: Instant,
    ) {
        self.records
            .lock()
            .push((object(worker), dp_rank, record.running_requests));
        self.changed.notify_waiters();
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        self.connected.lock().push(object(worker));
        self.changed.notify_waiters();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_carrier_that_switches_to_loads_is_reached_from_the_next_streams_connection_on() {
    use std::{future::Future, pin::pin, task::Context};

    for (base, replaced) in [
        ("grpc://shared-switch.invalid:9020", false),
        ("grpc://shared-switch-new.invalid:9020", true),
    ] {
        let cached = vec![Ok(load_of(0, 77)), Ok(load_of(1, 88))];
        let engine = ScriptedEngine::new(Script::Split {
            events: Box::new(Script::StreamOpen(vec![Ok(load_of(1, 1))])),
            loads: Box::new(Script::StreamOpen(cached)),
        });
        let collector = new_collector();
        let sink = Arc::new(LoadAndConnectSink::default());
        collector.set_load_sink(&sink);
        let [carrier, sibling] = [0, 1].map(|rank| engine.rank_worker(base, rank, 4));
        let seeded = [
            (&carrier, SubscriptionKind::Events),
            (&sibling, SubscriptionKind::Loads),
        ];
        seed_shared_slot(&collector, base, &seeded).await;
        let delivered = |record| sink.records.lock().contains(&record);
        sink.wait_for("the events stream delivers", || {
            delivered((object(&sibling), 1, 1))
        })
        .await;

        sink.clear();
        let moved = if replaced {
            engine.rank_worker(base, 0, 4)
        } else {
            Arc::clone(&carrier)
        };
        let to_loads = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Loads);
        let mut switch = pin!(collector.reconcile_worker(&moved, to_loads));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(switch.as_mut().poll(&mut cx).is_pending());
        sink.wait_for("the loads stream delivers its cached records", || {
            delivered((object(&sibling), 1, 88))
        })
        .await;
        let connected = sink.connected.lock().clone();
        assert!(
            connected.contains(&object(&moved)),
            "replaced={replaced}: the loads stream told the switching rank that it connected"
        );
        assert!(
            delivered((object(&moved), 0, 77)),
            "replaced={replaced}: the switching rank got the first record the engine had for it"
        );
        switch.await;
        assert_eq!(
            reach(&collector, base).await,
            objects([&moved, &sibling]),
            "the switch filed the rank once"
        );
        assert_eq!(engine.calls().len(), 2, "one stream after the switch");
        collector.stop().await;
    }
}

#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restarting_a_shared_loads_rank_keeps_its_connection_and_first_record() {
    use std::{future::Future, pin::pin, task::Context};

    let base = "grpc://shared-loads-restart.invalid:9019";
    let engine = FedEngine::default();
    let collector = new_collector();
    let sink = Arc::new(LoadAndConnectSink::default());
    collector.set_load_sink(&sink);
    let ranks = [engine.rank(base, 0), engine.rank(base, 1)];
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    sink.wait_for("initial shared loads stream connects", || {
        engine.calls() == 1 && !sink.connected.lock().is_empty()
    })
    .await;
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    engine.send(1, 1);
    sink.wait_for("initial stream delivers rank 1 record", || {
        sink.records.lock().contains(&(object(&ranks[1]), 1, 1))
    })
    .await;

    sink.clear();
    engine.set_cached(&[(0, 77), (1, 88)]);
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    *collector.before_lift_turn.lock() = Some((entered_tx, release_rx));
    let mut restart = pin!(collector.restart_worker_stream(&ranks[0], SubscriptionKind::Loads));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            restart.as_mut().poll(&mut cx).is_pending(),
            "restart waits for the old shared loads task to exit"
        );
    }
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("old shared loads task reaches before_lift_turn")
        .expect("before_lift_turn entered channel");
    let _ = release_tx.send(());

    sink.wait_for(
        "replacement stream connects and delivers cached sibling record",
        || engine.calls() == 2 && sink.records.lock().contains(&(object(&ranks[1]), 1, 88)),
    )
    .await;
    restart.await;

    let connected = sink.connected.lock().clone();
    assert!(
        connected.contains(&object(&ranks[0])),
        "restarting rank receives stream_connected from replacement stream: {connected:?}"
    );
    assert!(
        connected.contains(&object(&ranks[1])),
        "sibling rank receives stream_connected: {connected:?}"
    );
    let got = sink.records.lock().clone();
    assert!(
        got.contains(&(object(&ranks[0]), 0, 77)),
        "restarting rank receives first cached record from replacement stream: {got:?}"
    );
    assert!(
        got.contains(&(object(&ranks[1]), 1, 88)),
        "sibling rank receives first cached record: {got:?}"
    );
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    assert!(
        !logs_contain("fresh snapshot"),
        "loads-only restart must not log fresh snapshot"
    );
    assert!(logs_contain("Restarting KV event subscription"));
    assert!(logs_contain("Loads"));
    collector.stop().await;
}

#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restarting_a_shared_loads_rank_on_events_carrier_restarts_shared_events_stream() {
    struct CountingRemoveSink(AtomicUsize);

    impl KvEventSink for CountingRemoveSink {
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

        fn removed_count(&self, (): ()) -> usize {
            self.0.fetch_add(1, Ordering::Relaxed);
            0
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct EventsCarrierHost {
        sink: Arc<CountingRemoveSink>,
        calls: parking_lot::Mutex<Vec<String>>,
    }

    impl KvEventHost for EventsCarrierHost {
        type Sink = CountingRemoveSink;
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
        ) -> Option<KvEventFeed<CountingRemoveSink>> {
            self.calls
                .lock()
                .push(format!("open {model} {}", worker.url()));
            Some((Arc::clone(&self.sink), ()))
        }

        fn model_left(&self, model: &str) {
            self.calls.lock().push(format!("model_left {model}"));
        }
    }

    let base = "grpc://shared-events-carrier-loads-restart.invalid:9021";
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(0, 10)), Ok(load_of(1, 11))]),
        Script::StreamOpen(vec![Ok(load_of(0, 77)), Ok(load_of(1, 88))]),
    ]));
    let remove_sink = Arc::new(CountingRemoveSink(AtomicUsize::new(0)));
    let host = Arc::new(EventsCarrierHost {
        sink: Arc::clone(&remove_sink),
        calls: parking_lot::Mutex::new(Vec::new()),
    });
    let collector = KvEventCollector::new(Arc::clone(&host));
    let sink = Arc::new(LoadAndConnectSink::default());
    collector.set_load_sink(&sink);
    let rank0 = engine.rank_worker(base, 0, 2);
    let rank1 = engine.rank_worker(base, 1, 2);

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0, SubscriptionKind::Events),
            (&rank1, SubscriptionKind::Loads),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared events stream connects");
    sink.wait_for("initial events stream delivers both ranks' loads", || {
        let recs = sink.records.lock();
        recs.contains(&(object(&rank0), 0, 10)) && recs.contains(&(object(&rank1), 1, 11))
    })
    .await;

    sink.clear();
    collector
        .restart_worker_stream(&rank1, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("respawned shared events stream connects");
    sink.wait_for(
        "replacement events stream connects and delivers cached loads to both ranks",
        || {
            let conn = sink.connected.lock();
            let recs = sink.records.lock();
            conn.contains(&object(&rank0))
                && conn.contains(&object(&rank1))
                && recs.contains(&(object(&rank0), 0, 77))
                && recs.contains(&(object(&rank1), 1, 88))
        },
    )
    .await;

    assert_eq!(
        remove_sink.0.load(Ordering::Relaxed),
        1,
        "restarting Loads member on Events carrier must drop old Events sink state before respawn"
    );
    assert_eq!(
        host.calls.lock().as_slice(),
        [
            format!("enroll unknown {}", rank0.url()),
            format!("open unknown {}", rank0.url()),
            format!("enroll unknown {}", rank0.url()),
            format!("open unknown {}", rank0.url()),
        ],
        "respawned Events carrier must re-enroll without firing model_left"
    );
    assert!(
        !logs_contain("for a fresh snapshot"),
        "Loads member restart on Events carrier must log requested Loads kind, not fresh snapshot"
    );
    assert!(logs_contain("Restarting KV event subscription"));
    assert!(logs_contain("Loads"));
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restart_worker_stream_returning_skip_retires_refused_worker_pushed_loads_only() {
    use std::sync::atomic::AtomicU8;

    use crate::{health::liveness, test_support::LoadReaders};

    struct ModeOpenHost(AtomicU8);

    impl KvEventHost for ModeOpenHost {
        type Sink = NullSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<NullSink>> {
            (self.0.load(Ordering::Acquire) == 0).then(|| (Arc::new(NullSink), ()))
        }

        fn open_stream(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> KvEventOpen<NullSink> {
            match self.0.load(Ordering::Acquire) {
                0 => KvEventOpen::Feed((Arc::new(NullSink), ())),
                1 => KvEventOpen::Skip,
                _ => KvEventOpen::LoadsOnly,
            }
        }
    }

    let stalled_batch = |rank: i32, running: u32| KvEventBatch {
        dp_rank: Some(rank),
        load: Some(EngineLoad {
            running_requests: running,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };

    // Case 1: solo Events worker restarted -> Skip clears pushed_loads, stall, and monitor report.
    let solo_base = "grpc://restart-skip-solo.invalid:9022";
    let solo_engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(stalled_batch(0, 3))]));
    let solo_host = Arc::new(ModeOpenHost(AtomicU8::new(0)));
    let solo_registry = Arc::new(WorkerRegistry::new());
    let solo_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&solo_registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let solo_collector = KvEventCollector::new(Arc::clone(&solo_host));
    solo_collector.set_worker_registry(&solo_registry);
    solo_collector.set_load_sink(&solo_monitor);
    let solo = solo_engine.rank_worker(solo_base, 0, 2);
    solo.set_status(WorkerStatus::Ready);
    solo_registry.register(Arc::clone(&solo)).expect("register");
    let solo_rt = solo.runtime_state().expect("runtime");

    solo_collector
        .on_worker_added(&solo, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !(solo_rt.pushes_load_records() && solo_rt.engine_stalled()) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("solo initial pushed load recorded");
    solo_monitor.flush_pushed_for_test();
    assert_eq!(solo.stall_reason(), Some(StallReason::Wedged));
    assert!(solo_monitor.load_snapshot().get(solo.url()).is_some());
    assert!(solo_monitor.has_receipt(solo.url(), 0));

    solo_host.0.store(1, Ordering::Release);
    solo_collector
        .restart_worker_stream(&solo, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !solo_collector.task_ended(solo.url()).await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("solo skipped replacement task ended");

    assert!(
        !solo_rt.pushes_load_records(),
        "terminal Skip on restart must clear pushed_loads on the refused worker"
    );
    assert!(!solo_rt.engine_stalled());
    assert_eq!(solo.stall_reason(), None);
    assert!(solo_monitor.load_snapshot().get(solo.url()).is_none());
    assert!(!solo_monitor.has_receipt(solo.url(), 0));
    solo_rt.set_last_contact_for_test(1);
    liveness::sweep_with(
        &solo,
        Duration::from_secs(60),
        Duration::ZERO,
        Duration::from_secs(15),
    );
    assert_eq!(
        solo.stall_reason(),
        None,
        "stale sweep must not mark Skip-refused worker Unreachable"
    );
    solo_collector.stop().await;

    // Case 2: shared Events + Loads slot restarted -> Skip retires only the refused carrier.
    let shared_base = "grpc://restart-skip-shared.invalid:9023";
    let shared_engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(stalled_batch(0, 4)), Ok(stalled_batch(1, 5))]),
        Script::Open,
    ]));
    let shared_host = Arc::new(ModeOpenHost(AtomicU8::new(0)));
    let shared_registry = Arc::new(WorkerRegistry::new());
    let shared_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&shared_registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let shared_collector = KvEventCollector::new(Arc::clone(&shared_host));
    shared_collector.set_worker_registry(&shared_registry);
    shared_collector.set_load_sink(&shared_monitor);
    let rank0 = shared_engine.rank_worker(shared_base, 0, 2);
    let rank1 = shared_engine.rank_worker(shared_base, 1, 2);
    for w in [&rank0, &rank1] {
        w.set_status(WorkerStatus::Ready);
        shared_registry.register(Arc::clone(w)).expect("register");
    }
    let rt0 = rank0.runtime_state().expect("rt0");
    let rt1 = rank1.runtime_state().expect("rt1");

    seed_shared_slot(
        &shared_collector,
        shared_base,
        &[
            (&rank0, SubscriptionKind::Events),
            (&rank1, SubscriptionKind::Loads),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !(rt0.pushes_load_records()
            && rt0.engine_stalled()
            && rt1.pushes_load_records()
            && rt1.engine_stalled())
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("both ranks received initial pushed loads");
    shared_monitor.flush_pushed_for_test();
    assert!(shared_monitor.load_snapshot().get(rank0.url()).is_some());
    assert!(shared_monitor.load_snapshot().get(rank1.url()).is_some());

    shared_host.0.store(1, Ordering::Release);
    shared_collector
        .restart_worker_stream(&rank0, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), shared_engine.wait_calls(2))
        .await
        .expect("sibling Loads stream spawns after carrier Skip");
    let active_members: Vec<_> = {
        let handles = shared_collector.worker_handles.lock().await;
        let Some(Slot::Active(sub)) = handles.get(shared_base) else {
            panic!("expected active Loads slot for sibling after carrier Skip");
        };
        sub.roster
            .upgrade()
            .expect("sibling Loads stream runs")
            .load()
            .all()
            .iter()
            .map(object)
            .collect()
    };
    assert_eq!(active_members, vec![object(&rank1)]);
    assert!(
        !rt0.pushes_load_records(),
        "refused carrier must clear pushed_loads when sibling takes over"
    );
    assert!(!rt0.engine_stalled());
    assert_eq!(rank0.stall_reason(), None);
    assert!(shared_monitor.load_snapshot().get(rank0.url()).is_none());
    assert!(!shared_monitor.has_receipt(rank0.url(), 0));
    assert!(
        rt1.pushes_load_records(),
        "Loads sibling must retain pushed_loads across carrier Skip"
    );
    assert!(shared_monitor.load_snapshot().get(rank1.url()).is_some());
    assert!(shared_monitor.has_receipt(rank1.url(), 1));
    shared_collector.stop().await;

    // Case 3: LoadsOnly fallback on restart must keep pushed_loads active.
    let lo_base = "grpc://restart-loadsonly.invalid:9024";
    let lo_engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(stalled_batch(0, 6))]),
        Script::Open,
    ]));
    let lo_host = Arc::new(ModeOpenHost(AtomicU8::new(0)));
    let lo_registry = Arc::new(WorkerRegistry::new());
    let lo_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&lo_registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        true,
    ));
    let lo_collector = KvEventCollector::new(Arc::clone(&lo_host));
    lo_collector.set_worker_registry(&lo_registry);
    lo_collector.set_load_sink(&lo_monitor);
    let lo = lo_engine.rank_worker(lo_base, 0, 2);
    lo.set_status(WorkerStatus::Ready);
    lo_registry.register(Arc::clone(&lo)).expect("register");
    let lo_rt = lo.runtime_state().expect("lo rt");

    lo_collector
        .on_worker_added(&lo, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !(lo_rt.pushes_load_records()
            && lo_rt.engine_stalled()
            && lo_monitor.has_receipt(lo.url(), 0))
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("initial load recorded");
    lo_monitor.flush_pushed_for_test();
    assert!(lo_monitor.load_snapshot().get(lo.url()).is_some());

    lo_host.0.store(2, Ordering::Release);
    lo_collector
        .restart_worker_stream(&lo, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), lo_engine.wait_calls(2))
        .await
        .expect("LoadsOnly fallback stream connects");
    assert!(
        lo_rt.pushes_load_records(),
        "LoadsOnly fallback must preserve pushed_loads"
    );
    assert!(lo_monitor.load_snapshot().get(lo.url()).is_some());
    assert!(lo_monitor.has_receipt(lo.url(), 0));
    lo_collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restart_worker_stream_restarts_an_ended_skipped_slot_with_live_delivery() {
    struct AdmitNotifySink(tokio::sync::Notify);

    impl KvEventSink for AdmitNotifySink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            self.0.notify_waiters();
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

    struct ToggleSkipHost {
        refuses: AtomicBool,
        calls: parking_lot::Mutex<Vec<String>>,
        sink: Arc<AdmitNotifySink>,
    }

    impl KvEventHost for ToggleSkipHost {
        type Sink = AdmitNotifySink;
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
        ) -> Option<KvEventFeed<AdmitNotifySink>> {
            self.calls
                .lock()
                .push(format!("open {model} {}", worker.url()));
            (!self.refuses.load(Ordering::Acquire)).then(|| (Arc::clone(&self.sink), ()))
        }

        fn model_left(&self, model: &str) {
            self.calls.lock().push(format!("model_left {model}"));
        }
    }

    #[derive(Default)]
    struct LoadCollector(parking_lot::Mutex<Vec<(usize, i32, u32)>>);

    impl PushedLoadSink for LoadCollector {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            _received_at: Instant,
        ) {
            self.0
                .lock()
                .push((object(worker), dp_rank, record.running_requests));
        }

        fn stream_connected(&self, _: &Arc<dyn Worker>) {}
    }

    let base = "grpc://restart-skipped-live.invalid:9020";
    let batch = KvEventBatch {
        dp_rank: Some(0),
        load: Some(EngineLoad {
            running_requests: 42,
            load_only: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(batch)]));
    let admit_sink = Arc::new(AdmitNotifySink(tokio::sync::Notify::new()));
    let host = Arc::new(ToggleSkipHost {
        refuses: AtomicBool::new(true),
        calls: parking_lot::Mutex::new(Vec::new()),
        sink: Arc::clone(&admit_sink),
    });
    let loads = Arc::new(LoadCollector::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_load_sink(&loads);
    let worker = engine.rank_worker(base, 0, 2);
    let url = worker.url().to_string();

    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !collector.task_ended(&url).await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("skipped task ended");
    let before = collector.slot_ids(&url).await.0.expect("ended slot");

    host.refuses.store(false, Ordering::Release);
    let admitted = admit_sink.0.notified();
    tokio::pin!(admitted);
    admitted.as_mut().enable();
    collector
        .restart_worker_stream(&worker, SubscriptionKind::Events)
        .await;
    let after = collector.slot_ids(&url).await.0.expect("restarted slot");
    assert_ne!(after, before);

    tokio::time::timeout(Duration::from_secs(5), admitted)
        .await
        .expect("restarted stream admitted batch");
    assert_eq!(
        loads.0.lock().as_slice(),
        [(object(&worker), 0, 42)],
        "clear_refused must reopen DeliveryGate so restarted skipped slot delivers loads"
    );
    assert_eq!(
        host.calls.lock().as_slice(),
        [
            format!("enroll unknown {url}"),
            format!("open unknown {url}"),
            format!("enroll unknown {url}"),
            format!("open unknown {url}"),
        ]
    );
    collector.stop().await;
}
