//! The collector's cases of the stream that several workers share: the rank
//! workers of one engine that ask for its load records.

use std::{any::Any, collections::HashMap, sync::atomic::AtomicUsize, time::Instant};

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
    kv_events::{stats::KvBatchDisposition, subscription::AFTER_GATE_ENTER},
    test_support::{no_health_check, LoadReaders, Script, ScriptedEngine, WorkerMonitor},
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

struct GatedLoadSink {
    monitor: Arc<WorkerMonitor>,
    gate: parking_lot::Mutex<Option<RemoveGate>>,
    gate_when: fn(&EngineLoad) -> bool,
}

impl GatedLoadSink {
    fn new(monitor: Arc<WorkerMonitor>, gate: RemoveGate) -> Arc<Self> {
        Self::when(monitor, gate, |_| true)
    }

    fn when(
        monitor: Arc<WorkerMonitor>,
        gate: RemoveGate,
        gate_when: fn(&EngineLoad) -> bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            monitor,
            gate: parking_lot::Mutex::new(Some(gate)),
            gate_when,
        })
    }
}

impl PushedLoadSink for GatedLoadSink {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
    ) {
        if (self.gate_when)(record) {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
        }
        Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        self.monitor.stream_connected(worker);
    }
}

async fn records(reached: &Reached, count: usize) -> Vec<(usize, i32, u32)> {
    wait_until("the records reach the sink", || {
        reached.records().len() >= count
    })
    .await;
    reached.records()
}

async fn reach<H: KvEventHost>(collector: &KvEventCollector<H>, url: &str) -> Vec<usize> {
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
    let (slots, host, sinks, registry, gens, freed_places, stopped, avail_lock, has_waiting) = (
        Arc::clone(&collector.worker_handles),
        Arc::clone(&collector.host),
        Arc::clone(&collector.load_sink),
        Arc::clone(&collector.worker_registry),
        Arc::clone(&collector.worker_generations),
        collector.freed_places.clone(),
        Arc::clone(&collector.stopped),
        Arc::clone(&collector.avail_lock),
        Arc::clone(&collector.has_waiting),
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
            gens: &gens,
            freed_places: &freed_places,
            stopped: &stopped,
            avail_lock: &avail_lock,
            has_waiting: &has_waiting,
        };
        KvEventCollector::<RecordingHost>::lift_turn(&start, &task_key, id, false, None).await;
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
                served: HashSet::from([rank0.url().to_string()]),
                roster: weak_roster,
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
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
                served: HashSet::from([rank0.url().to_string()]),
                roster: weak_roster,
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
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
                served: HashSet::from([rank0.url().to_string()]),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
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
                served: HashSet::from([rank0.url().to_string()]),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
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
                KvEventCollector::settle(&mut handles, &start, URL_BASE, r0_left, None)
            else {
                panic!("carrier leave reserves slot");
            };
            let _ = sub.shutdown_tx.send(());
            let r1_left = handles
                .leave(URL_BASE, &rank1_url)
                .map(|m| (rank1_url.as_str(), m));
            assert!(matches!(
                KvEventCollector::settle(&mut handles, &start, URL_BASE, r1_left, None),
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

fn zmq_scripted_rank(
    engine: &ScriptedEngine,
    base: &str,
    rank: usize,
    size: usize,
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(base)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .health_config(no_health_check())
            .engine_connector(Arc::new(engine.clone()))
            .dp_config(rank, size)
            .build(),
    )
}

#[traced_test]
#[tokio::test]
async fn a_same_rank_object_switching_kind_moves_between_loads_and_events_slots() {
    let base = "grpc://shared-same-kind:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..3)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    let stays = ranks[0].url();
    let (loads_before, _) = collector.slot_ids(stays).await;
    let calls = |count| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count));
    calls(1).await.expect("shared loads stream subscribes");

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Events)
        .await;
    calls(3)
        .await
        .expect("restarted loads stream upgrades to shared events stream");
    assert!(logs_contain("switching stream kind"));
    assert!(!logs_contain("re-registered worker"));
    let (own, _) = collector.slot_ids(ranks[1].url()).await;
    let (shared, _) = collector.slot_ids(stays).await;
    assert!(own.is_some() && own == shared);
    assert_ne!(
        shared, loads_before,
        "shared slot upgraded to an events stream"
    );
    assert_eq!(reach(&collector, stays).await, objects(&ranks));
    assert!(ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Loads)
        .await;
    calls(4)
        .await
        .expect("leaving events carrier downgrades slot to loads stream");
    let (downgraded, _) = collector.slot_ids(stays).await;
    assert!(downgraded.is_some() && downgraded != shared);
    assert_eq!(
        collector.slot_ids(ranks[1].url()).await,
        (downgraded, None),
        "rank 1 rejoined live shared loads stream without restarting siblings"
    );
    assert_eq!(reach(&collector, stays).await, objects(&ranks));
    assert_eq!(
        engine.calls().len(),
        4,
        "rejoining loads did not restart siblings"
    );
    assert!(!ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    assert!(host
        .calls()
        .contains(&format!("model_left {UNKNOWN_MODEL_ID}")));
    collector.stop().await;
}

#[tokio::test]
async fn shared_events_slot_preserves_member_lifecycle_on_stop_and_kind_switch() {
    let base = "grpc://shared-events-stop-switch:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    host.remove_count.store(1, Ordering::Relaxed);
    let collector = KvEventCollector::new(Arc::clone(&host));
    let ranks: Vec<_> = (0..4)
        .map(|rank| engine.rank_worker(base, rank, 4))
        .collect();
    seed_shared_slot(
        &collector,
        base,
        &[
            (&ranks[0], SubscriptionKind::Events),
            (&ranks[1], SubscriptionKind::Events),
            (&ranks[2], SubscriptionKind::Events),
            (&ranks[3], SubscriptionKind::Events),
        ],
    )
    .await;
    let calls = |count| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count));
    calls(1).await.expect("carrier subscribes");
    let carrier_slot = collector.slot_ids(ranks[0].url()).await;
    let subscribed = |w: &Arc<dyn Worker>| {
        w.runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed)
    };

    let mut freed_rx = collector.freed_places.subscribe();
    collector.stop_worker_stream(&ranks[1]).await;
    let (model, _) = tokio::time::timeout(Duration::from_secs(2), freed_rx.recv())
        .await
        .expect("non-carrier stop publishes freed place")
        .expect("channel open");
    assert_eq!(&*model, UNKNOWN_MODEL_ID);
    assert_eq!(collector.slot_ids(ranks[0].url()).await, carrier_slot);
    assert_eq!(engine.calls().len(), 1);
    assert!(host
        .calls()
        .contains(&format!("remove_member {base} {}", ranks[1].url())));
    assert!(!host.calls().iter().any(|c| c.starts_with("model_left")));
    assert!(!subscribed(&ranks[1]) && subscribed(&ranks[0]));
    assert_eq!(
        reach(&collector, ranks[0].url()).await,
        objects([&ranks[0], &ranks[2], &ranks[3]])
    );

    collector
        .on_worker_added(&ranks[2], SubscriptionKind::Loads)
        .await;
    assert_eq!(collector.slot_ids(ranks[2].url()).await, carrier_slot);
    assert_eq!(collector.slot_ids(ranks[0].url()).await, carrier_slot);
    assert_eq!(engine.calls().len(), 1);
    assert!(host
        .calls()
        .contains(&format!("remove_member {base} {}", ranks[2].url())));
    assert!(!subscribed(&ranks[2]) && subscribed(&ranks[0]));
    assert_eq!(
        reach(&collector, ranks[0].url()).await,
        objects([&ranks[0], &ranks[2], &ranks[3]])
    );

    collector.stop_worker_stream(&ranks[0]).await;
    calls(2).await.expect("rank 3 takes over as carrier");
    let handoff_slot = collector.slot_ids(ranks[3].url()).await.0;
    assert!(handoff_slot.is_some() && handoff_slot != carrier_slot.0);
    assert!(!subscribed(&ranks[0]) && subscribed(&ranks[3]));
    assert!(!host.calls().iter().any(|c| c.starts_with("model_left")));

    collector.stop_worker_stream(&ranks[3]).await;
    calls(3).await.expect("rank 2 downgrades slot to loads");
    let loads_slot = collector.slot_ids(ranks[2].url()).await.0;
    assert!(loads_slot.is_some() && loads_slot != handoff_slot);
    assert_eq!(collector.slot_ids(ranks[3].url()).await, (None, None));
    assert!(!subscribed(&ranks[3]));
    assert!(host
        .calls()
        .contains(&format!("model_left {UNKNOWN_MODEL_ID}")));
    collector.stop().await;
}

#[traced_test]
#[tokio::test]
async fn restarting_a_shared_loads_rank_keeps_its_connection_and_first_record() {
    #[derive(Default)]
    struct LoadAndConnectSink {
        connected: parking_lot::Mutex<Vec<usize>>,
        records: parking_lot::Mutex<Vec<(usize, i32, u32)>>,
    }

    impl LoadAndConnectSink {
        fn clear(&self) {
            self.connected.lock().clear();
            self.records.lock().clear();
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
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.connected.lock().push(object(worker));
        }
    }

    let base = "grpc://shared-loads-restart:9000";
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
    wait_until("initial shared loads stream opens", || {
        engine.calls() == 1 && !sink.connected.lock().is_empty()
    })
    .await;
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    engine.send(1, 1);
    wait_until("initial stream drains", || {
        sink.records.lock().contains(&(object(&ranks[1]), 1, 1))
    })
    .await;

    sink.clear();
    engine.set_cached(&[(0, 77), (1, 88)]);
    let mut restart =
        std::pin::pin!(collector.restart_worker_stream(&ranks[0], SubscriptionKind::Loads));
    {
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "restart waits for the old shared loads task to exit"
        );
    }

    wait_until(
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_streaming_replacement_after_stop_clears_late_pushed_load_on_task_exit() {
    use std::{future::Future, task::Context};

    let make_unranked = |engine: &FedEngine, url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(engine.clone()))
                .build(),
        )
    };

    for (drop_replace, url) in [
        (false, "grpc://paused-push-own-await:9000"),
        (true, "grpc://paused-push-own-drop:9000"),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let sink = GatedLoadSink::new(monitor, (entered_tx, release_rx));
        let engine = FedEngine::default();
        let collector = new_collector();
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let first = make_unranked(&engine, url);
        registry.register(Arc::clone(&first)).expect("register");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        wait_until("own loads stream opens", || {
            engine.calls() == 1 && engine.open() == 1
        })
        .await;
        let rt = first.runtime_state().expect("runtime");

        engine.send(0, 7);
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("push_load entered")
            .expect("entered channel");

        let mut stop = std::pin::pin!(collector.stop_worker_stream(&first));
        {
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                stop.as_mut().poll(&mut cx).is_pending(),
                "stop waits for draining stream paused in push_load"
            );
        }
        assert!(collector.slot_ids(url).await.1.is_some());

        let second = make_unranked(&engine, url);
        registry.register_or_replace(Arc::clone(&second));
        assert!(Arc::ptr_eq(&rt, &second.runtime_state().expect("runtime")));

        if drop_replace {
            {
                let mut replace = std::pin::pin!(collector.on_worker_added_without_stream(&second));
                let mut cx = Context::from_waker(futures::task::noop_waker_ref());
                let _ = replace.as_mut().poll(&mut cx);
            }
            let _ = release_tx.send(());
        } else {
            let mut replace = std::pin::pin!(collector.on_worker_added_without_stream(&second));
            let replace_done = {
                let mut cx = Context::from_waker(futures::task::noop_waker_ref());
                replace.as_mut().poll(&mut cx).is_ready()
            };
            let _ = release_tx.send(());
            if !replace_done {
                replace.await;
            }
        }
        stop.await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert!(
            !rt.pushes_load_records(),
            "drop_replace={drop_replace}: non-streaming replacement must not retain pushed_loads after late in-flight push_load"
        );
        collector.stop().await;
    }

    let base = "grpc://paused-push-shared:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::new(monitor, (entered_tx, release_rx));
    let engine = FedEngine::default();
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let ranks = [engine.rank(base, 0), engine.rank(base, 1)];
    for worker in &ranks {
        registry.register(Arc::clone(worker)).expect("register");
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    wait_until("shared loads stream opens", || {
        engine.calls() == 1 && engine.open() == 1
    })
    .await;
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    let rt1 = ranks[1].runtime_state().expect("runtime");

    engine.send(1, 9);
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("shared push_load entered")
        .expect("entered channel");

    let mut stop = std::pin::pin!(collector.stop_worker_stream(&ranks[1]));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop waits for shared loads stream paused in push_load"
        );
    }
    assert!(collector.slot_ids(ranks[0].url()).await.1.is_some());

    let second = engine.rank(base, 1);
    registry.register_or_replace(Arc::clone(&second));
    assert!(Arc::ptr_eq(&rt1, &second.runtime_state().expect("runtime")));

    let mut replace = std::pin::pin!(collector.on_worker_added_without_stream(&second));
    let replace_done = {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        replace.as_mut().poll(&mut cx).is_ready()
    };
    let _ = release_tx.send(());
    if !replace_done {
        replace.await;
    }
    stop.await;

    assert!(
        !rt1.pushes_load_records(),
        "shared loads non-streaming replacement must not retain pushed_loads after late in-flight push_load"
    );
    wait_until("remaining rank restarts shared loads stream", || {
        engine.calls() == 2 && engine.open() == 1
    })
    .await;
    assert_eq!(
        reach(&collector, ranks[0].url()).await,
        objects([&ranks[0]])
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejoin_invalidates_queued_forget_loads_so_old_removal_keeps_new_stream_wedged_veto() {
    use std::{future::Future, task::Context};

    let base = "grpc://rejoin-keeps-wedged:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (events_entered_tx, events_entered_rx) = oneshot::channel();
    let (events_release_tx, events_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((events_entered_tx, events_release_rx));
    let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
    let (loads_release_tx, loads_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::new(monitor, (loads_entered_tx, loads_release_rx));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 5))]),
        Script::Open,
    ]));
    let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank_a = zmq_scripted_rank(&engine, base, 1, 4);
    let url = rank_a.url().to_string();
    registry.register(Arc::clone(&rank_a)).expect("register A");
    collector
        .on_worker_added(&rank_a, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
        .await
        .expect("A loads push_load entered")
        .expect("entered channel");
    let rt = rank_a.runtime_state().expect("runtime");

    let rank_b = engine.rank_worker(base, 1, 4);
    let grpc_key = KvEventCollector::<GatedRestartHost>::slot_key(&rank_b).to_string();
    registry.register_or_replace(Arc::clone(&rank_b));
    assert!(Arc::ptr_eq(&rt, &rank_b.runtime_state().expect("runtime")));

    let mut removal = std::pin::pin!(collector.on_worker_removed(&url));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            removal.as_mut().poll(&mut cx).is_pending(),
            "A's ZMQ Loads removal pauses in push_load"
        );
    }
    assert!(collector.slot_ids(&url).await.1.is_some());

    {
        let mut without = std::pin::pin!(collector.on_worker_added_without_stream(&rank_b));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            without.as_mut().poll(&mut cx).is_pending(),
            "non-streaming add queues B on A's draining ZMQ slot and waits"
        );
    }

    collector
        .on_worker_added(&rank_b, SubscriptionKind::Events)
        .await;
    wait_until("B events stream opens", || {
        host.opens.load(Ordering::Relaxed) == 1
    })
    .await;
    rt.note_load_record();
    liveness::on_load_report(
        &rank_b,
        Some(rt.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank_b.stall_reason(), Some(StallReason::Wedged));
    assert!(rt.engine_stalled());
    assert!(rt.pushes_load_records());

    #[expect(
        clippy::disallowed_methods,
        reason = "drives B's Events->Loads switch concurrently while A's removal is paused"
    )]
    let switch = tokio::spawn({
        let collector = Arc::clone(&collector);
        let rank_b = Arc::clone(&rank_b);
        async move {
            collector
                .on_worker_added(&rank_b, SubscriptionKind::Loads)
                .await;
        }
    });
    tokio::time::timeout(Duration::from_secs(5), events_entered_rx)
        .await
        .expect("B entered sink removal")
        .expect("entered channel");
    wait_until(
        "B left Events and is unfiled waiting on its Events reservation",
        || {
            collector
                .worker_handles
                .try_lock()
                .is_ok_and(|h| h.key_of(&url).is_none() && h.get(&grpc_key).is_some())
        },
    )
    .await;
    assert!(!switch.is_finished());
    assert!(collector.slot_ids(&url).await.1.is_some());
    assert_eq!(rank_b.stall_reason(), Some(StallReason::Wedged));

    let _ = loads_release_tx.send(());
    removal.await;
    assert_eq!(
        rank_b.stall_reason(),
        Some(StallReason::Wedged),
        "A's deferred reset must not clear B's newer Wedged veto during Events->Loads switch"
    );
    assert!(
        rt.engine_stalled(),
        "A's deferred reset must not clear B's newer engine_stalled flag"
    );
    assert!(
        rt.pushes_load_records(),
        "A's deferred reset must not clear B's newer pushed_loads mark"
    );

    let _ = events_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), switch)
        .await
        .expect("Events->Loads switch completes after Events lifts")
        .expect("switch task");
    assert_eq!(rank_b.stall_reason(), Some(StallReason::Wedged));
    assert!(rt.engine_stalled());
    assert!(rt.pushes_load_records());
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_streaming_registration_waits_only_for_draining_slots_that_served_its_url() {
    use std::{future::Future, task::Context};

    let make_plain = |engine: &FedEngine, url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(engine.clone()))
                .build(),
        )
    };

    let base = "grpc://unrelated-plain-events:9000";
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((entered_tx, release_rx));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let registry = Arc::new(WorkerRegistry::new());
    collector.set_worker_registry(&registry);
    let engine = ScriptedEngine::new(Script::Open);

    let plain = engine.worker(base);
    registry
        .register(Arc::clone(&plain))
        .expect("register plain");
    collector
        .on_worker_added(&plain, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("plain events stream opens");

    registry.remove_by_url(base);
    let mut removal = std::pin::pin!(collector.on_worker_removed(base));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            removal.as_mut().poll(&mut cx).is_pending(),
            "plain Events removal pauses in sink cleanup"
        );
    }
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("plain entered sink removal")
        .expect("entered channel");
    assert!(collector.slot_ids(base).await.1.is_some());

    let rank1 = engine.rank_worker(base, 1, 4);
    registry
        .register(Arc::clone(&rank1))
        .expect("register rank1");
    {
        let mut add = std::pin::pin!(collector.on_worker_added_without_stream(&rank1));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            add.as_mut().poll(&mut cx).is_ready(),
            "non-streaming rank registration must not block on unrelated unranked Events removal at same base URL"
        );
    }

    let plain_next = engine.worker(base);
    registry
        .register(Arc::clone(&plain_next))
        .expect("register plain replacement");
    let mut plain_add = std::pin::pin!(collector.on_worker_added_without_stream(&plain_next));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            plain_add.as_mut().poll(&mut cx).is_pending(),
            "non-streaming replacement for the served unranked URL still waits for its draining Events slot"
        );
    }
    let _ = release_tx.send(());
    plain_add.await;
    removal.await;
    collector.stop().await;

    let base = "grpc://unrelated-loads-rank:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::new(monitor, (entered_tx, release_rx));
    let engine = FedEngine::default();
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank0 = engine.rank(base, 0);
    registry
        .register(Arc::clone(&rank0))
        .expect("register rank0");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    wait_until("rank0 shared loads stream opens", || {
        engine.calls() == 1 && engine.open() == 1
    })
    .await;
    let rt0 = rank0.runtime_state().expect("runtime");

    engine.send(0, 5);
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("rank0 push_load entered")
        .expect("entered channel");

    let mut stop = std::pin::pin!(collector.stop_worker_stream(&rank0));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop waits for draining shared loads stream"
        );
    }

    let plain = make_plain(&engine, base);
    registry
        .register(Arc::clone(&plain))
        .expect("register plain");
    {
        let mut add = std::pin::pin!(collector.on_worker_added_without_stream(&plain));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            add.as_mut().poll(&mut cx).is_ready(),
            "non-streaming unranked registration must not block on draining shared Loads slot"
        );
    }

    let rank2 = engine.rank(base, 2);
    registry
        .register(Arc::clone(&rank2))
        .expect("register rank2");
    {
        let mut add = std::pin::pin!(collector.on_worker_added_without_stream(&rank2));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            add.as_mut().poll(&mut cx).is_ready(),
            "non-streaming unserved rank must not block on draining shared Loads slot that never served it"
        );
    }

    let rank0_next = engine.rank(base, 0);
    registry.register_or_replace(Arc::clone(&rank0_next));
    assert!(Arc::ptr_eq(
        &rt0,
        &rank0_next.runtime_state().expect("runtime")
    ));
    let mut replace = std::pin::pin!(collector.on_worker_added_without_stream(&rank0_next));
    {
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            replace.as_mut().poll(&mut cx).is_pending(),
            "non-streaming replacement for served rank0 still waits for draining shared Loads slot"
        );
    }
    let _ = release_tx.send(());
    replace.await;
    stop.await;
    assert!(
        !rt0.pushes_load_records(),
        "draining shared Loads slot clears served rank0 replacement's late pushed_loads mark"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceling_kind_switch_requeues_forget_loads_on_draining_stream() {
    use std::{future::Future, task::Context};

    let base = "grpc://cancel-switch-requeue:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
        r.engine_silence_ms.is_some()
    });
    let stalled_batch = KvEventBatch {
        dp_rank: Some(1),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 1)),
            Ok(stalled_batch),
        ])),
    });
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let slot_key = KvEventCollector::<RecordingHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");
    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("stalled push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());
    assert_eq!(rank.stall_reason(), None);

    {
        let mut switch = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            switch.as_mut().poll(&mut cx).is_pending(),
            "Loads->Events switch waits on draining Loads slot R1"
        );
        assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
        assert!(collector.slot_ids(&slot_key).await.1.is_some());
    }
    let cleared_on_cancel = !rt.pushes_load_records() && !rt.engine_stalled();
    assert!(
        collector.slot_ids(&slot_key).await.1.is_some(),
        "draining Loads slot R1 is still paused in push_load"
    );

    let _ = release_tx.send(());
    wait_until("draining Loads slot R1 lifted", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(&slot_key).is_none())
    })
    .await;

    assert_eq!(
        (
            cleared_on_cancel,
            rt.pushes_load_records(),
            rt.engine_stalled(),
            rank.stall_reason(),
        ),
        (true, false, false, None),
        "canceling Loads->Events switch must clear flags and requeue forget_loads on draining Loads slot R1"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_worker_stream_after_rejoin_restores_forget_loads_on_older_draining_slot() {
    use std::{future::Future, task::Context};

    let base = "grpc://stop-after-rejoin:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::new(monitor, (entered_tx, release_rx));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 5))]),
        Script::Open,
    ]));
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank_zmq = zmq_scripted_rank(&engine, base, 1, 4);
    let url = rank_zmq.url().to_string();
    registry
        .register(Arc::clone(&rank_zmq))
        .expect("register zmq rank");
    collector
        .on_worker_added(&rank_zmq, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("R1 push_load entered")
        .expect("entered channel");
    let rt = rank_zmq.runtime_state().expect("runtime");

    let rank_grpc = engine.rank_worker(base, 1, 4);
    let grpc_key = KvEventCollector::<RecordingHost>::slot_key(&rank_grpc).to_string();
    registry.register_or_replace(Arc::clone(&rank_grpc));
    assert!(Arc::ptr_eq(
        &rt,
        &rank_grpc.runtime_state().expect("runtime")
    ));

    {
        let mut stop1 = std::pin::pin!(collector.on_worker_added_without_stream(&rank_grpc));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            stop1.as_mut().poll(&mut cx).is_pending(),
            "first stop pauses on draining ZMQ slot R1"
        );
    }
    assert!(collector.slot_ids(&url).await.1.is_some());

    collector
        .on_worker_added(&rank_grpc, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("rejoined gRPC Loads stream opens");
    assert!(collector.slot_ids(&grpc_key).await.0.is_some());
    assert!(matches!(
        collector.worker_handles.lock().await.get(&url),
        Some(Slot::Removing(_))
    ));

    let mut stop2 = Box::pin(collector.stop_worker_stream(&rank_grpc));
    tokio::select! {
        biased;
        () = &mut stop2 => panic!("second stop must wait for older draining ZMQ slot R1"),
        () = async {
            wait_until("rejoined gRPC Loads slot R2 exited and lifted", || {
                collector
                    .worker_handles
                    .try_lock()
                    .is_ok_and(|h| h.key_of(&url).is_none() && h.get(&grpc_key).is_none())
            })
            .await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        } => {}
    }
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    assert!(
        stop2.as_mut().poll(&mut cx).is_pending(),
        "second stop must remain pending while older draining ZMQ slot R1 is gated"
    );
    assert!(
        collector.slot_ids(&url).await.1.is_some(),
        "older draining ZMQ slot R1 stays gated until released"
    );

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut stop2)
        .await
        .expect("second stop finishes after older R1 exits");
    assert_eq!(
        collector.slot_ids(&url).await,
        (None, None),
        "second stop returns only after older draining ZMQ slot R1 lifts"
    );
    assert!(
        !rt.pushes_load_records(),
        "stop_worker_stream after rejoin must restore forget_loads on older draining slot R1"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceled_duplicate_add_deferred_retire_keeps_wedged_veto_across_kind_switch() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://cancel-dup-switch:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
        r.engine_silence_ms.is_some()
    });
    let stalled_batch = KvEventBatch {
        dp_rank: Some(1),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 1)),
            Ok(stalled_batch),
        ])),
    });
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let loads_key = KvEventCollector::<RecordingHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");
    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("stalled push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());
    assert_eq!(rank.stall_reason(), None);

    let mut deferred_done = collector.deferred_retires.subscribe();
    let slot_guard = collector.worker_handles.lock().await;
    let mut dup_add = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            dup_add.as_mut().poll(cx).is_pending(),
            "duplicate add suspends on contended slot lock"
        );
        Poll::Ready(())
    })
    .await;
    let mut switch = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "switch queues behind contended slot lock"
        );
        Poll::Ready(())
    })
    .await;
    drop(dup_add);
    drop(slot_guard);

    tokio::select! {
        biased;
        () = &mut switch => panic!("Loads->Events switch must wait on gated Loads slot R1"),
        res = tokio::time::timeout(Duration::from_secs(5), deferred_done.changed()) => {
            res.expect("deferred cleanup ran after switch left Loads")
                .expect("deferred retire channel open");
        }
    }
    assert!(
        collector.worker_handles.lock().await.key_of(&url).is_none(),
        "switch left Loads before deferred cleanup ran"
    );
    assert!(
        collector.slot_ids(&loads_key).await.1.is_some(),
        "draining Loads slot R1 is still paused in push_load"
    );

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut switch)
        .await
        .expect("Loads->Events switch finishes after R1 exits");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("Events stream opens");

    assert!(collector.slot_ids(&url).await.0.is_some());
    assert_eq!(
        (
            rank.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, true),
        "canceled duplicate add deferred cleanup must not erase fresh Wedged veto across Loads->Events switch"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceled_overlapping_loads_add_after_switch_leave_keeps_wedged_veto() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://overlap-after-switch-leave:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
        r.engine_silence_ms.is_some()
    });
    let stalled_batch = KvEventBatch {
        dp_rank: Some(1),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 1)),
            Ok(stalled_batch),
        ])),
    });
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let loads_key = KvEventCollector::<RecordingHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");
    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("stalled push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());
    assert_eq!(rank.stall_reason(), None);

    let mut switch = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "Loads->Events switch waits on gated Loads slot R1"
        );
        Poll::Ready(())
    })
    .await;
    assert!(
        collector.worker_handles.lock().await.key_of(&url).is_none(),
        "switch left Loads before overlapping add starts"
    );
    assert!(
        collector.slot_ids(&loads_key).await.1.is_some(),
        "draining Loads slot R1 is still paused in push_load"
    );

    {
        let mut overlap = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                overlap.as_mut().poll(cx).is_pending(),
                "overlapping Loads add waits on draining Loads slot R1"
            );
            Poll::Ready(())
        })
        .await;
    }
    assert!(
        rt.pushes_load_records(),
        "dropping overlapping Loads add must not clear pushed_loads while switch is active"
    );

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut switch)
        .await
        .expect("Loads->Events switch finishes after R1 exits");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("Events stream opens");

    assert!(collector.slot_ids(&url).await.0.is_some());
    assert_eq!(
        (
            rank.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, true),
        "canceled overlapping Loads add after switch leave must not erase fresh Wedged veto"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn passive_retry_wait_keeps_fresh_wedged_veto_when_retry_succeeds() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://passive-retry-keeps-wedged:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
        r.engine_silence_ms.is_some()
    });
    let stalled_batch = KvEventBatch {
        dp_rank: Some(1),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 1)), Ok(stalled_batch)]),
        Script::Open,
    ]));
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let loads_key = KvEventCollector::<RecordingHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");
    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("stalled push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());

    let mut switch = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "Loads->Events switch waits on gated Loads slot R1"
        );
        Poll::Ready(())
    })
    .await;
    assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
    assert!(collector.slot_ids(&loads_key).await.1.is_some());

    let mut deferred_done = collector.deferred_retires.subscribe();
    let slot_guard = collector.worker_handles.lock().await;
    let mut retry = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "retry suspends on contended slot lock ahead of deferred cleanup"
        );
        Poll::Ready(())
    })
    .await;
    drop(switch);
    drop(slot_guard);

    tokio::select! {
        biased;
        () = &mut retry => panic!("retry must wait on gated Loads slot R1"),
        res = tokio::time::timeout(Duration::from_secs(5), deferred_done.changed()) => {
            res.expect("canceled switch deferred cleanup ran")
                .expect("deferred retire channel open");
        }
    }
    assert!(
        !rt.pushes_load_records(),
        "canceled switch deferred cleanup clears pushed_loads during passive retry wait"
    );

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut retry)
        .await
        .expect("retry joins Loads after R1 lifts");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("rejoined Loads stream opens");

    assert!(collector.slot_ids(&loads_key).await.0.is_some());
    assert_eq!(
        (
            rank.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, true),
        "canceled switch deferred cleanup must not queue_forget and erase fresh Wedged veto before passive retry joins"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn uncontended_canceled_switch_keeps_fresh_wedged_veto_when_retry_succeeds() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://uncontended-retry-keeps-wedged:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
        r.engine_silence_ms.is_some()
    });
    let stalled_batch = KvEventBatch {
        dp_rank: Some(1),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 1)), Ok(stalled_batch)]),
        Script::Open,
    ]));
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let loads_key = KvEventCollector::<RecordingHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");
    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("stalled push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());

    let mut switch = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "Loads->Events switch waits on gated Loads slot R1"
        );
        Poll::Ready(())
    })
    .await;
    assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
    assert!(collector.slot_ids(&loads_key).await.1.is_some());

    drop(switch);
    assert!(
        !rt.pushes_load_records(),
        "uncontended canceled switch clears pushed_loads inline"
    );

    let mut retry = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "retry cancels queued forget_loads and waits on gated Loads slot R1"
        );
        Poll::Ready(())
    })
    .await;

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut retry)
        .await
        .expect("retry joins Loads after R1 lifts");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("rejoined Loads stream opens");

    assert!(collector.slot_ids(&loads_key).await.0.is_some());
    assert_eq!(
        (
            rank.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, true),
        "uncontended canceled switch must not let R1's reset erase fresh Wedged veto while retry waits"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn waiting_on_other_draining_slot_preserves_events_pushed_loads_reset() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://wait-other-slot-keeps-reset:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (events_entered_tx, events_entered_rx) = oneshot::channel();
    let (events_release_tx, events_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((events_entered_tx, events_release_rx));
    let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
    let (loads_release_tx, loads_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (loads_entered_tx, loads_release_rx), |r| {
        r.running_requests == 2
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(0, 1)),
            Ok(load_of(0, 2)),
        ])),
    });
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank0_zmq = zmq_scripted_rank(&engine, base, 0, 4);
    let rank1_grpc = engine.rank_worker(base, 1, 4);
    let url0 = rank0_zmq.url().to_string();
    let grpc_key = KvEventCollector::<GatedRestartHost>::slot_key(&rank1_grpc).to_string();
    registry
        .register(Arc::clone(&rank0_zmq))
        .expect("register rank0 zmq");
    registry
        .register(Arc::clone(&rank1_grpc))
        .expect("register rank1 grpc");

    collector
        .on_worker_added(&rank0_zmq, SubscriptionKind::Loads)
        .await;
    let rt0 = rank0_zmq.runtime_state().expect("rank0 runtime");
    tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
        .await
        .expect("rank0 ZMQ Loads push_load entered")
        .expect("entered channel");
    assert!(rt0.pushes_load_records());

    collector
        .on_worker_added(&rank1_grpc, SubscriptionKind::Events)
        .await;
    wait_until("rank1 Events stream opens", || {
        host.opens.load(Ordering::Relaxed) == 1
    })
    .await;

    let mut stop1 = Box::pin(collector.stop_worker_stream(&rank1_grpc));
    poll_fn(|cx| {
        assert!(
            stop1.as_mut().poll(cx).is_pending(),
            "rank1 Events stop waits on GatedRestartSink"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), events_entered_rx)
        .await
        .expect("rank1 Events teardown entered")
        .expect("entered channel");
    assert!(collector.slot_ids(&grpc_key).await.1.is_some());

    let rank0_grpc = engine.rank_worker(base, 0, 4);
    registry.register_or_replace(Arc::clone(&rank0_grpc));
    assert!(Arc::ptr_eq(
        &rt0,
        &rank0_grpc.runtime_state().expect("rank0 grpc runtime")
    ));
    rt0.note_load_record();

    let mut stop0 = Box::pin(collector.on_worker_added_without_stream(&rank0_grpc));
    poll_fn(|cx| {
        assert!(
            stop0.as_mut().poll(cx).is_pending(),
            "rank0 ZMQ stop waits on GatedLoadSink"
        );
        Poll::Ready(())
    })
    .await;
    assert!(collector.slot_ids(&url0).await.1.is_some());

    let mut add0 = Box::pin(collector.on_worker_added(&rank0_grpc, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            add0.as_mut().poll(cx).is_pending(),
            "rank0 Events add waits on rank1 draining gRPC slot"
        );
        Poll::Ready(())
    })
    .await;
    assert!(collector
        .worker_handles
        .lock()
        .await
        .key_of(&url0)
        .is_none());
    assert!(
        rt0.pushes_load_records(),
        "pushed_loads must stay armed before rank0 ZMQ draining slot lifts"
    );

    let _ = loads_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut stop0)
        .await
        .expect("rank0 ZMQ stop finishes once Loads gate opens");
    assert_eq!(collector.slot_ids(&url0).await, (None, None));
    assert!(
        collector.slot_ids(&grpc_key).await.1.is_some(),
        "rank1 gRPC slot stays draining while add0 waits"
    );
    let pushed_after_old_lift = rt0.pushes_load_records();

    let stale = Duration::from_millis(1);
    wait_until("rank0 contact ages past stale threshold", || {
        rt0.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank0_grpc,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    drop(add0);

    assert_eq!(
        (
            pushed_after_old_lift,
            rank0_grpc.stall_reason(),
            rt0.pushes_load_records(),
        ),
        (false, None, false),
        "waiting on rank1 gRPC slot must keep rank0 ZMQ pushed_loads reset and avoid false Unreachable veto"
    );

    let _ = events_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut stop1)
        .await
        .expect("rank1 Events stop finishes");
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retry_waiting_on_events_keeps_fresh_wedged_veto_when_loads_lifts_first() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for cancel_retry in [false, true] {
        let base = if cancel_retry {
            "grpc://retry-events-loads-lifts-cancel:9000"
        } else {
            "grpc://retry-events-loads-lifts-rejoin:9000"
        };
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (events_entered_tx, events_entered_rx) = oneshot::channel();
        let (events_release_tx, events_release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((events_entered_tx, events_release_rx));
        let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
        let (loads_release_tx, loads_release_rx) = sync_mpsc::channel();
        let sink = GatedLoadSink::when(monitor, (loads_entered_tx, loads_release_rx), |r| {
            r.running_requests == 2
        });
        let engine = ScriptedEngine::new(Script::Split {
            events: Box::new(Script::Open),
            loads: Box::new(Script::StreamOpen(vec![
                Ok(load_of(1, 1)),
                Ok(load_of(1, 2)),
            ])),
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0_grpc = engine.rank_worker(base, 0, 4);
        let rank_zmq = zmq_scripted_rank(&engine, base, 1, 4);
        let url = rank_zmq.url().to_string();
        let grpc_key = KvEventCollector::<GatedRestartHost>::slot_key(&rank0_grpc).to_string();
        registry
            .register(Arc::clone(&rank0_grpc))
            .expect("register rank0 grpc");
        registry
            .register(Arc::clone(&rank_zmq))
            .expect("register rank1 zmq");

        collector
            .on_worker_added(&rank0_grpc, SubscriptionKind::Events)
            .await;
        wait_until("initial Events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        registry.remove_by_url(rank0_grpc.url());
        let mut stop = Box::pin(collector.on_worker_removed(rank0_grpc.url()));
        poll_fn(|cx| {
            assert!(
                stop.as_mut().poll(cx).is_pending(),
                "Events stop suspends on GatedRestartSink"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), events_entered_rx)
            .await
            .expect("Events teardown entered GatedRestartSink")
            .expect("entered channel");
        drop(stop);
        assert!(collector.slot_ids(&grpc_key).await.1.is_some());

        collector
            .on_worker_added(&rank_zmq, SubscriptionKind::Loads)
            .await;
        tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
            .await
            .expect("stalled Loads push_load entered")
            .expect("entered channel");
        let rt = rank_zmq.runtime_state().expect("runtime");
        assert!(rt.pushes_load_records());
        assert_eq!(rank_zmq.stall_reason(), None);

        let rank = engine.rank_worker(base, 1, 4);
        registry.register_or_replace(Arc::clone(&rank));
        assert!(Arc::ptr_eq(&rt, &rank.runtime_state().expect("runtime")));
        rt.note_load_record();

        {
            let mut stop_loads = Box::pin(collector.on_worker_added_without_stream(&rank));
            poll_fn(|cx| {
                assert!(
                    stop_loads.as_mut().poll(cx).is_pending(),
                    "non-streaming stop waits on gated ZMQ Loads slot"
                );
                Poll::Ready(())
            })
            .await;
        }
        assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
        assert!(collector.slot_ids(&url).await.1.is_some());

        let mut retry = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "retry claims only Events reset and waits on gated Events slot"
            );
            Poll::Ready(())
        })
        .await;
        {
            let handles = collector.worker_handles.lock().await;
            assert!(matches!(
                handles.get(&grpc_key),
                Some(Slot::Removing(res)) if res.forget_loads.is_empty()
            ));
            assert!(matches!(
                handles.get(&url),
                Some(Slot::Removing(res))
                    if res.forget_loads.iter().any(|(_, _, retire_stall)| *retire_stall)
            ));
        }

        liveness::on_load_report(
            &rank,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(rank.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(
            rt.pushes_load_records(),
            "pushed_loads must stay armed before Loads draining slot lifts"
        );

        let _ = loads_release_tx.send(());
        wait_until(
            "Loads reservation lifts after applying stalled report",
            || {
                collector
                    .worker_handles
                    .try_lock()
                    .is_ok_and(|h| h.get(&url).is_none())
            },
        )
        .await;
        assert_eq!(
            (
                rank.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records(),
            ),
            (Some(StallReason::Wedged), true, false),
            "lifting Loads while retry waits on Events must clear pushed_loads but defer stall retirement"
        );

        let stale = Duration::from_millis(1);
        wait_until("rank contact ages past stale threshold", || {
            rt.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &rank,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            rank.stall_reason(),
            Some(StallReason::Wedged),
            "cleared pushed_loads avoids false Unreachable while deferred stall preserves Wedged"
        );

        if cancel_retry {
            drop(retry);
            assert_eq!(
                (
                    rank.stall_reason(),
                    rt.engine_stalled(),
                    rt.pushes_load_records(),
                ),
                (None, false, false),
                "terminal cancellation of retry must retire deferred Wedged veto"
            );
            let _ = events_release_tx.send(());
            wait_until("Events reservation lifts after release", || {
                collector
                    .worker_handles
                    .try_lock()
                    .is_ok_and(|h| h.get(&grpc_key).is_none())
            })
            .await;
        } else {
            let _ = events_release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), &mut retry)
                .await
                .expect("retry joins Events after Events teardown lifts");
            wait_until("rejoined Events stream opens", || {
                host.opens.load(Ordering::Relaxed) == 2
            })
            .await;
            assert!(collector.slot_ids(&url).await.0.is_some());
            assert_eq!(
                (rank.stall_reason(), rt.engine_stalled()),
                (Some(StallReason::Wedged), true),
                "fresh Wedged veto must survive rejoin onto Events"
            );
        }
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generation_sync_resets_left_slot_so_canceled_old_switch_preserves_pushed_loads() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://sync-resets-left-slot:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (events_entered_tx, events_entered_rx) = oneshot::channel();
    let (events_release_tx, events_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((events_entered_tx, events_release_rx));
    let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
    let (loads_release_tx, loads_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (loads_entered_tx, loads_release_rx), |r| {
        r.running_requests == 7
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::StreamOpen(vec![Ok(load_of(1, 1))])),
        loads: Box::new(Script::StreamOpen(vec![Ok(load_of(1, 7))])),
    });
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank = engine.rank_worker(base, 1, 4);
    let url = rank.url().to_string();
    let slot_key = KvEventCollector::<GatedRestartHost>::slot_key(&rank).to_string();
    registry.register(Arc::clone(&rank)).expect("register rank");

    collector
        .on_worker_added(&rank, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
        .await
        .expect("Loads push_load entered")
        .expect("entered channel");
    let rt = rank.runtime_state().expect("runtime");

    let mut add_a = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            add_a.as_mut().poll(cx).is_pending(),
            "A's Loads->Events switch waits on gated Loads slot"
        );
        Poll::Ready(())
    })
    .await;
    assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
    assert!(collector.slot_ids(&slot_key).await.1.is_some());

    let _ = loads_release_tx.send(());
    wait_until(
        "Loads reservation lifts while add_a remains unpolled",
        || {
            collector
                .worker_handles
                .try_lock()
                .is_ok_and(|h| h.get(&slot_key).is_none())
        },
    )
    .await;

    collector
        .on_worker_added(&rank, SubscriptionKind::Events)
        .await;
    wait_until("B joins Events and receives a load record", || {
        host.opens.load(Ordering::Relaxed) == 1 && rt.pushes_load_records()
    })
    .await;

    let mut switch_c = Box::pin(collector.on_worker_added(&rank, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch_c.as_mut().poll(cx).is_pending(),
            "newer Events->Loads switch waits on gated Events teardown"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), events_entered_rx)
        .await
        .expect("Events teardown entered GatedRestartSink")
        .expect("entered channel");
    assert!(collector.worker_handles.lock().await.key_of(&url).is_none());
    assert!(collector.slot_ids(&slot_key).await.1.is_some());
    assert!(rt.pushes_load_records());

    {
        let mut handles = collector.worker_handles.lock().await;
        record_forget(&mut handles, &slot_key, &url, Arc::downgrade(&rank), true);
    }
    tokio::select! {
        biased;
        () = &mut add_a => panic!("A must wait on gated Events reservation after Loads lifts"),
        () = wait_until("A enters Events wait and runs take_forget + sync", || {
            collector.worker_handles.try_lock().is_ok_and(|h| {
                matches!(
                    h.get(&slot_key),
                    Some(Slot::Removing(res))
                        if res.forget_loads.iter().all(|(_, _, retire_stall)| !retire_stall)
                )
            })
        }) => {}
    }

    drop(add_a);
    assert!(
        rt.pushes_load_records(),
        "canceling A after sync adopts a newer switch's generation must keep pushed_loads while the newer switch is active"
    );

    let _ = events_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut switch_c)
        .await
        .expect("newer switch finishes after Events teardown lifts");
    assert!(collector.slot_ids(&slot_key).await.0.is_some());
    assert!(rt.pushes_load_records());
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_carrier_stop_and_replace_fence_in_flight_load_delivery() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct SignaledGatedSink {
        monitor: Arc<WorkerMonitor>,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        done: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
    }

    impl PushedLoadSink for SignaledGatedSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            let mut gated = false;
            if record.running_requests == 77 {
                if let Some((entered, release)) = self.gate.lock().take() {
                    gated = true;
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
            if gated {
                if let Some(tx) = self.done.lock().take() {
                    let _ = tx.send(());
                }
            }
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    for mode in [
        "stop-loads",
        "replace-loads",
        "stop-events",
        "drop-stop-loads",
    ] {
        let base = format!("grpc://fence-{mode}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let (done_tx, done_rx) = oneshot::channel();
        let sink = Arc::new(SignaledGatedSink {
            monitor,
            gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
            done: parking_lot::Mutex::new(Some(done_tx)),
        });
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(load_of(1, 77))]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1 = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        let rank1_kind = if mode == "stop-events" {
            SubscriptionKind::Events
        } else {
            SubscriptionKind::Loads
        };
        seed_shared_slot(
            &collector,
            &base,
            &[(&rank0, SubscriptionKind::Events), (&rank1, rank1_kind)],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("rank 1 push_load entered after roster.load()")
            .expect("entered channel");
        let carrier_slot = collector.slot_ids(rank0.url()).await;
        let rt = rank1.runtime_state().expect("runtime");

        let subject = if mode == "replace-loads" {
            let replacement = engine.rank_worker(&base, 1, 4);
            registry.register_or_replace(Arc::clone(&replacement));
            assert!(Arc::ptr_eq(
                &rt,
                &replacement.runtime_state().expect("replacement runtime")
            ));
            replacement
        } else {
            Arc::clone(&rank1)
        };

        let mut op: std::pin::Pin<Box<dyn Future<Output = ()> + '_>> = match mode {
            "replace-loads" => Box::pin(collector.on_worker_added_without_stream(&subject)),
            _ => Box::pin(collector.stop_worker_stream(&subject)),
        };

        let stopped_early = if mode == "stop-events" {
            tokio::select! {
                biased;
                () = &mut op => true,
                () = async {
                    wait_until("remove_member finished while push_load stays paused", || {
                        host.calls()
                            .iter()
                            .any(|c| c.starts_with(&format!("remove_member {base}")))
                    })
                    .await;
                    tokio::time::sleep(Duration::from_millis(25)).await;
                } => false,
            }
        } else {
            poll_fn(|cx| Poll::Ready(op.as_mut().poll(cx).is_ready())).await
        };

        if mode == "drop-stop-loads" {
            drop(op);
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("monitor push_load returned")
                .expect("done channel");
            wait_until("off-path delivery drain clears leaving", || {
                collector
                    .worker_handles
                    .try_lock()
                    .is_ok_and(|h| !h.leaving.contains_key(subject.url()))
            })
            .await;
        } else {
            let _ = release_tx.send(());
            if !stopped_early {
                tokio::time::timeout(Duration::from_secs(5), &mut op)
                    .await
                    .expect("leave finishes after in-flight push_load drains");
            }
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("monitor push_load returned")
                .expect("done channel");
        }

        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &subject,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            (
                stopped_early,
                rt.pushes_load_records(),
                subject.stall_reason()
            ),
            (false, false, None),
            "{mode}: non-carrier leave must fence in-flight push_load before clearing pushed_loads"
        );
        assert_eq!(
            collector.slot_ids(rank0.url()).await,
            carrier_slot,
            "{mode}: carrier Events stream stays active"
        );
        assert_eq!(
            engine.calls().len(),
            1,
            "{mode}: shared stream did not restart"
        );
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn switching_shared_events_carrier_to_loads_keeps_connection_and_first_record_and_cancellation(
) {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    #[derive(Default)]
    struct LoadAndConnectSink {
        connected: parking_lot::Mutex<Vec<usize>>,
        records: parking_lot::Mutex<Vec<(usize, i32, u32)>>,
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
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.connected.lock().push(object(worker));
        }
    }

    let base = "grpc://switch-events-carrier-first:9000";
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Open,
        Script::StreamOpen(vec![Ok(load_of(0, 77)), Ok(load_of(1, 88))]),
    ]));
    let host = GatedRestartHost::new((entered_tx, release_rx));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let sink = Arc::new(LoadAndConnectSink::default());
    collector.set_load_sink(&sink);
    let ranks = [
        engine.rank_worker(base, 0, 4),
        engine.rank_worker(base, 1, 4),
    ];
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared events stream opens");
    wait_until("initial stream connected", || {
        !sink.connected.lock().is_empty()
    })
    .await;
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));

    sink.connected.lock().clear();
    sink.records.lock().clear();
    let mut switch = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "carrier switch waits for old Events task to exit"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("teardown entered GatedRestartSink")
        .expect("entered channel");
    let _ = release_tx.send(());

    wait_until(
        "replacement Events stream connects and delivers cached sibling record before switch resumes",
        || {
            engine.calls().len() == 2
                && sink.records.lock().contains(&(object(&ranks[1]), 1, 88))
        },
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), &mut switch)
        .await
        .expect("carrier switch completes");

    let connected = sink.connected.lock().clone();
    assert!(
        connected.contains(&object(&ranks[0])),
        "switching rank must receive stream_connected from replacement stream: {connected:?}"
    );
    assert!(
        connected.contains(&object(&ranks[1])),
        "sibling rank receives stream_connected: {connected:?}"
    );
    let got = sink.records.lock().clone();
    assert!(
        got.contains(&(object(&ranks[0]), 0, 77)),
        "switching rank must receive first cached load from replacement stream: {got:?}"
    );
    assert!(got.contains(&(object(&ranks[1]), 1, 88)));
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    assert!(!ranks[0]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    assert!(ranks[1]
        .runtime_state()
        .and_then(|s| s.kv_event_totals())
        .is_some_and(|t| t.events_subscribed));
    assert_eq!(engine.calls().len(), 2);
    assert_eq!(host.model_lefts.load(Ordering::Relaxed), 0);
    collector.stop().await;

    // Cancellation during teardown must still leave the switching rank unfiled and retired.
    let cancel_base = "grpc://switch-events-carrier-cancel:9000";
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let cancel_host = GatedRestartHost::new((entered_tx, release_rx));
    let cancel_engine = ScriptedEngine::new(Script::Open);
    let registry = Arc::new(WorkerRegistry::new());
    let cancel_collector = KvEventCollector::new(Arc::clone(&cancel_host));
    cancel_collector.set_worker_registry(&registry);
    let cancel_ranks = [
        cancel_engine.rank_worker(cancel_base, 0, 4),
        cancel_engine.rank_worker(cancel_base, 1, 4),
    ];
    for worker in &cancel_ranks {
        registry.register(Arc::clone(worker)).expect("register");
        cancel_collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), cancel_engine.wait_calls(1))
        .await
        .expect("initial events stream opens");
    let rt0 = cancel_ranks[0].runtime_state().expect("runtime");
    rt0.note_load_record();
    liveness::on_load_report(
        &cancel_ranks[0],
        Some(rt0.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(cancel_ranks[0].stall_reason(), Some(StallReason::Wedged));

    {
        let mut canceled =
            Box::pin(cancel_collector.on_worker_added(&cancel_ranks[0], SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                canceled.as_mut().poll(cx).is_pending(),
                "carrier switch waits on gated sink teardown"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("teardown entered GatedRestartSink")
            .expect("entered channel");
    }
    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), cancel_engine.wait_calls(2))
        .await
        .expect("sibling rank opens replacement events stream");
    let successor_roster = {
        let handles = cancel_collector.worker_handles.lock().await;
        let Some(Slot::Active(sub)) = handles.get(cancel_base) else {
            panic!("replacement events slot active");
        };
        sub.roster
            .upgrade()
            .expect("live roster")
            .load()
            .all()
            .iter()
            .map(object)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        successor_roster,
        objects([&cancel_ranks[1]]),
        "canceled carrier switch must not join successor roster"
    );
    assert_eq!(
        cancel_collector.slot_ids(cancel_ranks[0].url()).await,
        (None, None)
    );
    assert!(!rt0.pushes_load_records());
    assert_eq!(cancel_ranks[0].stall_reason(), None);
    cancel_collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn superseded_member_excluded_from_rebuilt_roster_still_clears_replacement_pushed_loads() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    // Part A: terminal cleanup after carrier switch rebuilt roster without superseded rank 1.
    let base = "grpc://superseded-roster-clean:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 5))]),
        Script::Open,
    ]));
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1_a = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry
        .register(Arc::clone(&rank1_a))
        .expect("register r1a");
    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0, SubscriptionKind::Events),
            (&rank1_a, SubscriptionKind::Events),
        ],
    )
    .await;
    let rt = rank1_a.runtime_state().expect("runtime");
    wait_until("rank 1 receives load record", || rt.pushes_load_records()).await;

    let rank1_b = engine.rank_worker(base, 1, 4);
    registry.register_or_replace(Arc::clone(&rank1_b));
    assert!(Arc::ptr_eq(
        &rt,
        &rank1_b.runtime_state().expect("replacement runtime")
    ));

    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("carrier switch starts Loads stream");
    assert_eq!(reach(&collector, rank0.url()).await, objects([&rank0]));
    assert!(
        collector
            .worker_handles
            .lock()
            .await
            .key_of(rank1_b.url())
            .is_some(),
        "superseded rank 1 remains filed under the engine slot"
    );

    collector
        .retire_unstarted_stalls_async(&[Arc::clone(&rank1_b)])
        .await;
    assert!(
        !rt.pushes_load_records(),
        "terminal cleanup must clear replacement pushed_loads when superseded member is off roster"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1_b,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(rank1_b.stall_reason(), None);
    collector.stop().await;

    // Part B: terminal cleanup while draining stream still has an in-flight push for superseded rank 1.
    let drain_base = "grpc://superseded-roster-drain:9000";
    let drain_registry = Arc::new(WorkerRegistry::new());
    let drain_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&drain_registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(drain_monitor, (entered_tx, release_rx), |r| {
        r.running_requests == 99
    });
    let drain_engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 99))]),
        Script::Open,
    ]));
    let drain_collector = new_collector();
    drain_collector.set_worker_registry(&drain_registry);
    drain_collector.set_load_sink(&sink);

    let d_rank0 = drain_engine.rank_worker(drain_base, 0, 4);
    let d_rank1_a = drain_engine.rank_worker(drain_base, 1, 4);
    let d_rank2 = drain_engine.rank_worker(drain_base, 2, 4);
    drain_registry
        .register(Arc::clone(&d_rank0))
        .expect("register r0");
    drain_registry
        .register(Arc::clone(&d_rank1_a))
        .expect("register r1a");
    drain_registry
        .register(Arc::clone(&d_rank2))
        .expect("register r2");
    seed_shared_slot(
        &drain_collector,
        drain_base,
        &[
            (&d_rank0, SubscriptionKind::Events),
            (&d_rank1_a, SubscriptionKind::Events),
            (&d_rank2, SubscriptionKind::Loads),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("draining push_load entered for superseded rank 1")
        .expect("entered channel");
    let d_rt = d_rank1_a.runtime_state().expect("runtime");

    let d_rank1_b = drain_engine.rank_worker(drain_base, 1, 4);
    drain_registry.register_or_replace(Arc::clone(&d_rank1_b));
    assert!(Arc::ptr_eq(
        &d_rt,
        &d_rank1_b.runtime_state().expect("replacement runtime")
    ));

    let mut switch = Box::pin(drain_collector.on_worker_added(&d_rank0, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "carrier switch pauses on draining Events slot"
        );
        Poll::Ready(())
    })
    .await;
    assert!(drain_collector.slot_ids(drain_base).await.1.is_some());

    drain_collector
        .retire_unstarted_stalls_async(&[Arc::clone(&d_rank1_b)])
        .await;
    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut switch)
        .await
        .expect("carrier switch completes after draining push_load");
    tokio::time::timeout(Duration::from_secs(5), drain_engine.wait_calls(2))
        .await
        .expect("replacement Loads stream opens for ranks 0 and 2");
    assert_eq!(
        reach(&drain_collector, d_rank0.url()).await,
        objects([&d_rank0, &d_rank2])
    );
    assert!(
        !d_rt.pushes_load_records(),
        "draining writer exit must clear replacement pushed_loads even while superseded rank 1 remains filed"
    );
    wait_until("contact ages past stale threshold", || {
        d_rt.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &d_rank1_b,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(d_rank1_b.stall_reason(), None);
    drain_collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_carrier_stop_preserves_wedged_between_retrying_add_attempts() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://leaving-claims-reset:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&rank1, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("shared events stream opens");

    let rt = rank1.runtime_state().expect("runtime");
    rt.note_load_record();
    liveness::on_load_report(
        &rank1,
        Some(rt.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    assert!(rt.engine_stalled());

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((entered_tx, release_rx));
    {
        let mut stop = Box::pin(collector.stop_worker_stream(&rank1));
        poll_fn(|cx| {
            assert!(
                stop.as_mut().poll(cx).is_pending(),
                "non-carrier stop waits on gated remove_member_count"
            );
            Poll::Ready(())
        })
        .await;
    }
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("remove_member_count entered")
        .expect("entered channel");

    {
        let mut retry =
            Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Events));
        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "retrying add waits on leaving cleanup"
            );
            Poll::Ready(())
        })
        .await;
    }

    let _ = release_tx.send(());
    wait_until("leaving cleanup finished", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
    })
    .await;
    assert_eq!(
        (
            rank1.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, false),
        "non-carrier stop must clear pushed_loads while preserving Wedged between retrying add attempts"
    );

    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1.stall_reason(),
        Some(StallReason::Wedged),
        "stale sweep between retrying add attempts must not convert Wedged to Unreachable"
    );

    collector
        .retire_unstarted_stalls_async(&[Arc::clone(&rank1)])
        .await;
    assert_eq!(
        (
            rank1.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (None, false, false),
        "terminal cleanup clears Wedged and pushed_loads after retries exhaust"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_place_events_swap_tracks_predecessor_gate_drain_on_successor_stop() {
    struct SwapGatedSink {
        monitor: Arc<WorkerMonitor>,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        done: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
    }

    impl PushedLoadSink for SwapGatedSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            let mut gated = false;
            if record.running_requests == 77 {
                if let Some((entered, release)) = self.gate.lock().take() {
                    gated = true;
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
            if gated {
                if let Some(tx) = self.done.lock().take() {
                    let _ = tx.send(());
                }
            }
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    for mode in ["stop", "drop-stop"] {
        let base = format!("grpc://swap-drain-{mode}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let (done_tx, done_rx) = oneshot::channel();
        let sink = Arc::new(SwapGatedSink {
            monitor,
            gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
            done: parking_lot::Mutex::new(Some(done_tx)),
        });
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(load_of(1, 77))]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1_a = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry
            .register(Arc::clone(&rank1_a))
            .expect("register r1a");
        seed_shared_slot(
            &collector,
            &base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1_a, SubscriptionKind::Events),
            ],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("rank 1 predecessor push_load paused inside DeliveryGate")
            .expect("entered channel");
        let carrier_slot = collector.slot_ids(rank0.url()).await;
        let rt = rank1_a.runtime_state().expect("runtime");

        let rank1_b = engine.rank_worker(&base, 1, 4);
        registry.register_or_replace(Arc::clone(&rank1_b));
        assert!(Arc::ptr_eq(
            &rt,
            &rank1_b.runtime_state().expect("replacement runtime")
        ));
        collector
            .on_worker_added(&rank1_b, SubscriptionKind::Events)
            .await;
        assert_eq!(
            engine.calls().len(),
            1,
            "{mode}: in-place swap keeps stream"
        );
        assert_eq!(
            reach(&collector, rank0.url()).await,
            objects([&rank0, &rank1_b])
        );

        let prev_leaving_ids: HashSet<u64> = collector
            .worker_handles
            .lock()
            .await
            .leaving
            .get(rank1_b.url())
            .into_iter()
            .flatten()
            .map(|e| e.id)
            .collect();
        let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
        let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
        *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

        let mut stop = Box::pin(collector.stop_worker_stream(&rank1_b));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(stop.as_mut(), cx).is_pending(),
                "{mode}: successor stop waits on gated remove_member_count"
            );
            std::task::Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
            .await
            .expect("successor remove_member_count entered")
            .expect("entered channel");
        let mut successor_done = collector
            .worker_handles
            .lock()
            .await
            .leaving
            .get(rank1_b.url())
            .and_then(|list| list.iter().find(|e| !prev_leaving_ids.contains(&e.id)))
            .expect("successor leaving entry")
            .done
            .clone();
        let _ = rm_release_tx.send(());
        assert!(
            tokio::time::timeout(Duration::from_secs(5), successor_done.changed())
                .await
                .expect("successor Leaving.done closed while predecessor push_load stays paused")
                .is_err(),
            "{mode}: successor Leaving.done closes when B's cleanup finishes"
        );
        let stopped_early = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(std::future::Future::poll(stop.as_mut(), cx).is_ready())
        })
        .await;

        if mode == "drop-stop" {
            drop(stop);
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("predecessor push_load returned")
                .expect("done channel");
            wait_until("predecessor delivery drain clears leaving", || {
                collector
                    .worker_handles
                    .try_lock()
                    .is_ok_and(|h| !h.leaving.contains_key(rank1_b.url()))
            })
            .await;
        } else {
            let _ = release_tx.send(());
            if !stopped_early {
                tokio::time::timeout(Duration::from_secs(5), &mut stop)
                    .await
                    .expect("stop waits for predecessor delivery drain");
            }
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("predecessor push_load returned")
                .expect("done channel");
        }

        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &rank1_b,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            (
                stopped_early,
                rt.pushes_load_records(),
                rank1_b.stall_reason(),
            ),
            (false, false, None),
            "{mode}: successor stop must track predecessor DeliveryGate drain across in-place swap"
        );
        assert_eq!(collector.slot_ids(rank0.url()).await, carrier_slot);
        assert_eq!(engine.calls().len(), 1);
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retrying_add_after_non_carrier_stop_clears_pushed_loads_after_gated_delivery_and_non_retrying_drop_requeues_stall_retire(
) {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for retrying in [true, false] {
        let base = format!("grpc://leaving-delivery-claim-{retrying}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
            r.engine_silence_ms.is_some()
        });
        let stalled_batch = KvEventBatch {
            dp_rank: Some(1),
            load: Some(EngineLoad {
                running_requests: 1,
                load_only: true,
                engine_silence_ms: Some(5_000),
                engine_reports_steps: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(stalled_batch)]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1 = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        seed_shared_slot(
            &collector,
            &base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1, SubscriptionKind::Loads),
            ],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("stalled push_load paused inside DeliveryGate")
            .expect("entered channel");
        let rt = rank1.runtime_state().expect("runtime");

        {
            let mut stop = Box::pin(collector.stop_worker_stream(&rank1));
            poll_fn(|cx| {
                assert!(
                    stop.as_mut().poll(cx).is_pending(),
                    "non-carrier stop waits on gated push_load drain"
                );
                Poll::Ready(())
            })
            .await;
        }
        {
            let mut add: std::pin::Pin<Box<dyn Future<Output = ()> + '_>> = if retrying {
                Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Events))
            } else {
                Box::pin(collector.on_worker_added(&rank1, SubscriptionKind::Events))
            };
            poll_fn(|cx| {
                assert!(
                    add.as_mut().poll(cx).is_pending(),
                    "add claims leaving and waits on gated push_load drain"
                );
                Poll::Ready(())
            })
            .await;
        }

        let _ = release_tx.send(());
        wait_until("gated push_load drains and leaving clears", || {
            collector
                .worker_handles
                .try_lock()
                .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
        })
        .await;

        if retrying {
            assert_eq!(
                (
                    rank1.stall_reason(),
                    rt.engine_stalled(),
                    rt.pushes_load_records(),
                ),
                (Some(StallReason::Wedged), true, false),
                "retrying add must clear pushed_loads after gated delivery while preserving Wedged"
            );
            let stale = Duration::from_millis(1);
            wait_until("contact ages past stale threshold", || {
                rt.contact_age() >= stale
            })
            .await;
            liveness::sweep_with(
                &rank1,
                Duration::from_secs(60),
                Duration::from_secs(60),
                stale,
            );
            assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
            collector
                .retire_unstarted_stalls_async(&[Arc::clone(&rank1)])
                .await;
            assert_eq!(
                (
                    rank1.stall_reason(),
                    rt.engine_stalled(),
                    rt.pushes_load_records(),
                ),
                (None, false, false)
            );
        } else {
            assert_eq!(
                (
                    rank1.stall_reason(),
                    rt.engine_stalled(),
                    rt.pushes_load_records(),
                ),
                (None, false, false),
                "dropped non-retrying add must requeue full stall retirement on gated leaving entry"
            );
        }
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collector_stop_preserves_pending_non_carrier_liveness_resets() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://stop-preserves-leaving-resets:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    collector
        .on_worker_added(&rank1, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("shared events stream opens");

    let rt = rank1.runtime_state().expect("runtime");
    rt.note_load_record();
    liveness::on_load_report(
        &rank1,
        Some(rt.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    assert!(rt.engine_stalled());
    assert!(rt.pushes_load_records());

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((entered_tx, release_rx));

    let mut stop_rank = Box::pin(collector.stop_worker_stream(&rank1));
    poll_fn(|cx| {
        assert!(
            stop_rank.as_mut().poll(cx).is_pending(),
            "non-carrier stop waits on gated remove_member_count"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("remove_member_count entered")
        .expect("entered channel");

    let mut shutdown = Box::pin(collector.stop());
    poll_fn(|cx| {
        assert!(
            shutdown.as_mut().poll(cx).is_pending(),
            "collector stop waits for pending leaving cleanup"
        );
        Poll::Ready(())
    })
    .await;

    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut shutdown)
        .await
        .expect("collector stop finishes after leaving cleanup");
    tokio::time::timeout(Duration::from_secs(5), &mut stop_rank)
        .await
        .expect("stop_worker_stream finishes");

    assert_eq!(
        (
            rank1.stall_reason(),
            rt.engine_stalled(),
            rt.pushes_load_records(),
        ),
        (None, false, false),
        "collector stop must not discard pending non-carrier liveness resets"
    );
    assert!(collector.worker_handles.lock().await.leaving.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceled_carrier_switch_during_lift_registry_lookup_does_not_join_successor() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct GatedWorkerLookup {
        inner: Arc<WorkerRegistry>,
        target_url: String,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl WorkerLookup for GatedWorkerLookup {
        fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
            if url == self.target_url {
                if let Some((entered, release)) = self.gate.lock().take() {
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            self.inner.get_by_url(url)
        }
    }

    let base = "grpc://cancel-switch-during-lift-lookup:9000";
    let (sink_entered_tx, sink_entered_rx) = oneshot::channel();
    let (sink_release_tx, sink_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((sink_entered_tx, sink_release_rx));
    let engine = ScriptedEngine::new(Script::Open);
    let registry = Arc::new(WorkerRegistry::new());
    let ranks = [
        engine.rank_worker(base, 0, 4),
        engine.rank_worker(base, 1, 4),
    ];
    for worker in &ranks {
        registry.register(Arc::clone(worker)).expect("register");
    }

    let gated_lookup = Arc::new(GatedWorkerLookup {
        inner: Arc::clone(&registry),
        target_url: ranks[0].url().to_owned(),
        gate: parking_lot::Mutex::new(None),
    });
    let lookup_dyn: Arc<dyn WorkerLookup> = gated_lookup.clone();
    let collector = KvEventCollector::new(Arc::clone(&host));
    let _ = collector.worker_registry.set(Arc::downgrade(&lookup_dyn));

    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared events stream opens");

    let rt0 = ranks[0].runtime_state().expect("runtime");
    rt0.note_load_record();
    liveness::on_load_report(
        &ranks[0],
        Some(rt0.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(ranks[0].stall_reason(), Some(StallReason::Wedged));

    let mut switch = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "carrier switch waits on gated sink teardown"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
        .await
        .expect("teardown entered GatedRestartSink")
        .expect("entered channel");

    let (lookup_entered_tx, lookup_entered_rx) = oneshot::channel();
    let (lookup_release_tx, lookup_release_rx) = sync_mpsc::channel();
    *gated_lookup.gate.lock() = Some((lookup_entered_tx, lookup_release_rx));
    let _ = sink_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), lookup_entered_rx)
        .await
        .expect("lift_reservation paused in registry lookup after reading alive")
        .expect("lookup entered channel");

    let mut deferred = collector.deferred_retires.subscribe();
    drop(switch);
    let _ = lookup_release_tx.send(());

    tokio::time::timeout(Duration::from_secs(5), deferred.wait_for(|&n| n >= 1))
        .await
        .expect("deferred retirement finished")
        .expect("deferred watch");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("sibling rank opens replacement events stream");

    let successor_roster = {
        let handles = collector.worker_handles.lock().await;
        let Some(Slot::Active(sub)) = handles.get(base) else {
            panic!("replacement events slot active");
        };
        sub.roster
            .upgrade()
            .expect("live roster")
            .load()
            .all()
            .iter()
            .map(object)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        successor_roster,
        objects([&ranks[1]]),
        "switch canceled during lift_reservation registry lookup must not join successor roster"
    );
    assert_eq!(collector.slot_ids(ranks[0].url()).await, (None, None));
    assert!(!rt0.pushes_load_records());
    assert_eq!(ranks[0].stall_reason(), None);
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn carrier_stop_preserves_wedged_and_clears_pushed_loads_between_retrying_add_attempts() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for mode in ["stop", "without-stream"] {
        let base = format!("grpc://carrier-stop-retrying-{mode}:9000");
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let engine = ScriptedEngine::new(Script::Open);
        let registry = Arc::new(WorkerRegistry::new());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);

        let rank0 = engine.rank_worker(&base, 0, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
            .await
            .expect("carrier events stream opens");

        let rt = rank0.runtime_state().expect("runtime");
        rt.note_load_record();
        liveness::on_load_report(
            &rank0,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(rt.pushes_load_records());

        let target = if mode == "without-stream" {
            let next = engine.rank_worker(&base, 0, 4);
            registry.register_or_replace(Arc::clone(&next));
            {
                let mut stop = Box::pin(collector.on_worker_added_without_stream(&next));
                poll_fn(|cx| {
                    assert!(
                        stop.as_mut().poll(cx).is_pending(),
                        "{mode}: without-stream stop waits on gated carrier teardown"
                    );
                    Poll::Ready(())
                })
                .await;
            }
            rt.note_load_record();
            liveness::on_load_report(
                &next,
                Some(rt.as_ref()),
                0,
                Some(Duration::from_secs(5)),
                true,
                None,
            );
            next
        } else {
            {
                let mut stop = Box::pin(collector.stop_worker_stream(&rank0));
                poll_fn(|cx| {
                    assert!(
                        stop.as_mut().poll(cx).is_pending(),
                        "{mode}: carrier stop waits on gated teardown"
                    );
                    Poll::Ready(())
                })
                .await;
            }
            Arc::clone(&rank0)
        };
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("teardown entered GatedRestartSink")
            .expect("entered channel");

        {
            let mut retry =
                Box::pin(collector.on_worker_added_retrying(&target, SubscriptionKind::Events));
            poll_fn(|cx| {
                assert!(
                    retry.as_mut().poll(cx).is_pending(),
                    "{mode}: retrying add waits on Slot::Removing reservation"
                );
                Poll::Ready(())
            })
            .await;
        }

        let _ = release_tx.send(());
        wait_until("carrier Slot::Removing lifts", || {
            collector
                .worker_handles
                .try_lock()
                .is_ok_and(|h| h.get(&base).is_none())
        })
        .await;
        assert_eq!(
            (
                target.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records(),
            ),
            (Some(StallReason::Wedged), true, false),
            "{mode}: carrier stop must clear pushed_loads while preserving Wedged between retrying add attempts"
        );

        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &target,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            target.stall_reason(),
            Some(StallReason::Wedged),
            "{mode}: stale sweep between retrying add attempts must not convert Wedged to Unreachable"
        );

        collector
            .retire_unstarted_stalls_async(&[Arc::clone(&target)])
            .await;
        assert_eq!(
            (
                target.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records(),
            ),
            (None, false, false),
            "{mode}: terminal cleanup clears Wedged and pushed_loads after retries exhaust"
        );
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chained_in_place_events_swaps_do_not_block_on_predecessor_delivery_drain() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct ChainGatedSink {
        monitor: Arc<WorkerMonitor>,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        done: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
    }

    impl PushedLoadSink for ChainGatedSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            let mut gated = false;
            if record.running_requests == 77 {
                if let Some((entered, release)) = self.gate.lock().take() {
                    gated = true;
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
            if gated {
                if let Some(tx) = self.done.lock().take() {
                    let _ = tx.send(());
                }
            }
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    for stop_after_c in [false, true] {
        let base = format!("grpc://chained-in-place-swap-{stop_after_c}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let (done_tx, done_rx) = oneshot::channel();
        let sink = Arc::new(ChainGatedSink {
            monitor: Arc::clone(&monitor),
            gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
            done: parking_lot::Mutex::new(Some(done_tx)),
        });
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![
            Ok(load_of(1, 77)),
            Ok(load_of(1, 88)),
        ]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1_a = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry
            .register(Arc::clone(&rank1_a))
            .expect("register r1a");
        seed_shared_slot(
            &collector,
            &base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1_a, SubscriptionKind::Events),
            ],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("rank 1 predecessor A push_load paused inside DeliveryGate")
            .expect("entered channel");
        let rt = rank1_a.runtime_state().expect("runtime");

        let rank1_b = engine.rank_worker(&base, 1, 4);
        registry.register_or_replace(Arc::clone(&rank1_b));
        collector
            .on_worker_added(&rank1_b, SubscriptionKind::Events)
            .await;
        assert_eq!(
            reach(&collector, rank0.url()).await,
            objects([&rank0, &rank1_b])
        );

        let rank1_c = engine.rank_worker(&base, 1, 4);
        registry.register_or_replace(Arc::clone(&rank1_c));
        let mut swap_c = Box::pin(collector.on_worker_added(&rank1_c, SubscriptionKind::Events));
        let c_ready = poll_fn(|cx| Poll::Ready(swap_c.as_mut().poll(cx).is_ready())).await;
        drop(swap_c);
        assert!(
            c_ready,
            "second in-place Events swap C must not block on A's delivery-only drain"
        );
        assert_eq!(
            reach(&collector, rank0.url()).await,
            objects([&rank0, &rank1_c]),
            "roster must hold current handle C instead of superseded B"
        );
        assert_eq!(engine.calls().len(), 1);

        if stop_after_c {
            let prev_ids: HashSet<u64> = collector
                .worker_handles
                .lock()
                .await
                .leaving
                .get(rank1_c.url())
                .into_iter()
                .flatten()
                .map(|e| e.id)
                .collect();
            let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
            let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
            *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));
            let mut stop_c = Box::pin(collector.stop_worker_stream(&rank1_c));
            poll_fn(|cx| {
                assert!(stop_c.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
                .await
                .expect("C remove_member entered")
                .expect("rm entered");
            let mut c_done = collector
                .worker_handles
                .lock()
                .await
                .leaving
                .get(rank1_c.url())
                .and_then(|list| list.iter().find(|e| !prev_ids.contains(&e.id)))
                .expect("C leaving entry")
                .done
                .clone();
            let _ = rm_release_tx.send(());
            assert!(
                tokio::time::timeout(Duration::from_secs(5), c_done.changed())
                    .await
                    .expect("C leaving closed")
                    .is_err()
            );
            poll_fn(|cx| {
                assert!(
                    stop_c.as_mut().poll(cx).is_pending(),
                    "stop(C) must still wait on A's delivery-only drain"
                );
                Poll::Ready(())
            })
            .await;
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), &mut stop_c)
                .await
                .expect("stop(C) finishes after A drains");
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("A push_load finished")
                .expect("done channel");
            assert!(
                !rt.pushes_load_records(),
                "stop(C) must still clear A's late pushed_loads mark after chained swap"
            );
        } else {
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("predecessor A push_load returned")
                .expect("done channel");
            wait_until("subsequent load record accepted for C", || {
                monitor
                    .load_snapshot()
                    .report_for(&rank1_c)
                    .map(|(r, _)| r.total_running_reqs())
                    == Some(88)
            })
            .await;
        }
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retrying_add_after_canceled_non_carrier_switch_preserves_fresh_pushed_loads_on_rejoin_and_clears_when_abandoned(
) {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    #[derive(Clone, Copy, Debug)]
    enum RetryMode {
        Rejoin,
        DropBeforeRelease,
        DropAfterDrain,
    }

    for mode in [
        RetryMode::Rejoin,
        RetryMode::DropBeforeRelease,
        RetryMode::DropAfterDrain,
    ] {
        let base = format!("grpc://retry-fresh-pushed-{mode:?}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let sink = GatedLoadSink::when(monitor, (entered_tx, release_rx), |r| {
            r.running_requests == 77
        });
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(load_of(1, 77))]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1 = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        seed_shared_slot(
            &collector,
            &base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1, SubscriptionKind::Loads),
            ],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("healthy rank 1 delivery paused inside DeliveryGate")
            .expect("entered channel");
        let rt = rank1.runtime_state().expect("runtime");

        {
            let mut canceled =
                Box::pin(collector.on_worker_added(&rank1, SubscriptionKind::Events));
            poll_fn(|cx| {
                assert!(
                    canceled.as_mut().poll(cx).is_pending(),
                    "{mode:?}: normal Loads->Events switch waits on delivery drain"
                );
                Poll::Ready(())
            })
            .await;
        }

        let mut retry =
            Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Events));
        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "{mode:?}: retry claims Leaving and waits on delivery drain"
            );
            Poll::Ready(())
        })
        .await;

        let stale = Duration::from_millis(1);
        match mode {
            RetryMode::Rejoin => {
                let _ = release_tx.send(());
                tokio::time::timeout(Duration::from_secs(5), &mut retry)
                    .await
                    .expect("retry rejoins the same running stream");
                assert_eq!(engine.calls().len(), 1);
                assert_eq!(
                    reach(&collector, rank0.url()).await,
                    objects([&rank0, &rank1])
                );
                assert!(
                    rt.pushes_load_records(),
                    "successful retry must preserve fresh pushed_loads mark from released delivery"
                );
                wait_until("contact ages past stale threshold", || {
                    rt.contact_age() >= stale
                })
                .await;
                liveness::sweep_with(
                    &rank1,
                    Duration::from_secs(60),
                    Duration::from_secs(60),
                    stale,
                );
                assert_eq!(
                    rank1.stall_reason(),
                    Some(StallReason::Unreachable),
                    "preserved pushed_loads must keep stale-stream detection active after rejoin"
                );
            }
            RetryMode::DropBeforeRelease => {
                drop(retry);
                let _ = release_tx.send(());
                wait_until("leaving drains after retry abandoned", || {
                    collector
                        .worker_handles
                        .try_lock()
                        .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
                })
                .await;
                assert!(
                    !rt.pushes_load_records(),
                    "abandoned retry dropped before release must still clear pushed_loads"
                );
                wait_until("contact ages past stale threshold", || {
                    rt.contact_age() >= stale
                })
                .await;
                liveness::sweep_with(
                    &rank1,
                    Duration::from_secs(60),
                    Duration::from_secs(60),
                    stale,
                );
                assert_eq!(rank1.stall_reason(), None);
            }
            RetryMode::DropAfterDrain => {
                let _ = release_tx.send(());
                wait_until("leaving drains before retry is dropped", || {
                    collector
                        .worker_handles
                        .try_lock()
                        .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
                })
                .await;
                drop(retry);
                assert!(
                    !rt.pushes_load_records(),
                    "abandoned retry dropped after drain before rejoin must still clear pushed_loads"
                );
                wait_until("contact ages past stale threshold", || {
                    rt.contact_age() >= stale
                })
                .await;
                liveness::sweep_with(
                    &rank1,
                    Duration::from_secs(60),
                    Duration::from_secs(60),
                    stale,
                );
                assert_eq!(rank1.stall_reason(), None);
            }
        }
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceling_first_carrier_switch_during_lift_lookup_still_promotes_surviving_loads_waiter() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    #[derive(Default)]
    struct LoadAndConnectSink {
        connected: parking_lot::Mutex<Vec<usize>>,
        records: parking_lot::Mutex<Vec<(usize, i32, u32)>>,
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
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.connected.lock().push(object(worker));
        }
    }

    struct GatedWorkerLookup {
        inner: Arc<WorkerRegistry>,
        target_url: String,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl WorkerLookup for GatedWorkerLookup {
        fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
            if url == self.target_url {
                if let Some((entered, release)) = self.gate.lock().take() {
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            self.inner.get_by_url(url)
        }
    }

    let base = "grpc://cancel-first-keep-second-waiter:9000";
    let (sink_entered_tx, sink_entered_rx) = oneshot::channel();
    let (sink_release_tx, sink_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((sink_entered_tx, sink_release_rx));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Open,
        Script::StreamOpen(vec![Ok(load_of(0, 77)), Ok(load_of(1, 88))]),
    ]));
    let registry = Arc::new(WorkerRegistry::new());
    let ranks = [
        engine.rank_worker(base, 0, 4),
        engine.rank_worker(base, 1, 4),
    ];
    for worker in &ranks {
        registry.register(Arc::clone(worker)).expect("register");
    }

    let gated_lookup = Arc::new(GatedWorkerLookup {
        inner: Arc::clone(&registry),
        target_url: ranks[0].url().to_owned(),
        gate: parking_lot::Mutex::new(None),
    });
    let lookup_dyn: Arc<dyn WorkerLookup> = gated_lookup.clone();
    let sink = Arc::new(LoadAndConnectSink::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    let _ = collector.worker_registry.set(Arc::downgrade(&lookup_dyn));
    collector.set_load_sink(&sink);

    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared events stream opens");
    wait_until("initial stream connected", || {
        !sink.connected.lock().is_empty()
    })
    .await;
    sink.connected.lock().clear();
    sink.records.lock().clear();

    let mut switch1 = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch1.as_mut().poll(cx).is_pending(),
            "first carrier switch waits on gated sink teardown"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
        .await
        .expect("teardown entered GatedRestartSink")
        .expect("entered channel");

    let mut add2 = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            add2.as_mut().poll(cx).is_pending(),
            "second same-worker Loads add waits on Slot::Removing reservation"
        );
        Poll::Ready(())
    })
    .await;

    let (lookup_entered_tx, lookup_entered_rx) = oneshot::channel();
    let (lookup_release_tx, lookup_release_rx) = sync_mpsc::channel();
    *gated_lookup.gate.lock() = Some((lookup_entered_tx, lookup_release_rx));
    let _ = sink_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), lookup_entered_rx)
        .await
        .expect("lift_reservation paused in registry lookup")
        .expect("lookup entered channel");

    let mut deferred = collector.deferred_retires.subscribe();
    drop(switch1);
    let _ = lookup_release_tx.send(());

    wait_until(
        "replacement stream connects and delivers sibling cached load before add2 resumes",
        || engine.calls().len() == 2 && sink.records.lock().contains(&(object(&ranks[1]), 1, 88)),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), deferred.wait_for(|&n| n >= 1))
        .await
        .expect("canceled switch1 deferred cleanup finished")
        .expect("deferred watch");

    let connected = sink.connected.lock().clone();
    assert!(
        connected.contains(&object(&ranks[0])),
        "surviving waiter must keep rank 0 on successor roster for stream_connected: {connected:?}"
    );
    let got = sink.records.lock().clone();
    assert!(
        got.contains(&(object(&ranks[0]), 0, 77)),
        "surviving waiter must receive rank 0's first cached load: {got:?}"
    );
    tokio::time::timeout(Duration::from_secs(5), &mut add2)
        .await
        .expect("surviving waiter completes");
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    assert_eq!(engine.calls().len(), 2);
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceled_retrying_carrier_switch_during_lift_lookup_clears_pushed_loads_and_preserves_wedged(
) {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct GatedWorkerLookup {
        inner: Arc<WorkerRegistry>,
        target_url: String,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl WorkerLookup for GatedWorkerLookup {
        fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
            if url == self.target_url {
                if let Some((entered, release)) = self.gate.lock().take() {
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            self.inner.get_by_url(url)
        }
    }

    let base = "grpc://cancel-retrying-switch-lookup:9000";
    let (sink_entered_tx, sink_entered_rx) = oneshot::channel();
    let (sink_release_tx, sink_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((sink_entered_tx, sink_release_rx));
    let engine = ScriptedEngine::new(Script::Open);
    let registry = Arc::new(WorkerRegistry::new());
    let ranks = [
        engine.rank_worker(base, 0, 4),
        engine.rank_worker(base, 1, 4),
    ];
    for worker in &ranks {
        registry.register(Arc::clone(worker)).expect("register");
    }

    let gated_lookup = Arc::new(GatedWorkerLookup {
        inner: Arc::clone(&registry),
        target_url: ranks[0].url().to_owned(),
        gate: parking_lot::Mutex::new(None),
    });
    let lookup_dyn: Arc<dyn WorkerLookup> = gated_lookup.clone();
    let collector = KvEventCollector::new(Arc::clone(&host));
    let _ = collector.worker_registry.set(Arc::downgrade(&lookup_dyn));

    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared events stream opens");

    let rt0 = ranks[0].runtime_state().expect("runtime");
    rt0.note_load_record();
    liveness::on_load_report(
        &ranks[0],
        Some(rt0.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(ranks[0].stall_reason(), Some(StallReason::Wedged));
    assert!(rt0.engine_stalled());
    assert!(rt0.pushes_load_records());

    let mut switch =
        Box::pin(collector.on_worker_added_retrying(&ranks[0], SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            switch.as_mut().poll(cx).is_pending(),
            "retrying carrier switch waits on gated sink teardown"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
        .await
        .expect("teardown entered GatedRestartSink")
        .expect("entered channel");

    let (lookup_entered_tx, lookup_entered_rx) = oneshot::channel();
    let (lookup_release_tx, lookup_release_rx) = sync_mpsc::channel();
    *gated_lookup.gate.lock() = Some((lookup_entered_tx, lookup_release_rx));
    let _ = sink_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), lookup_entered_rx)
        .await
        .expect("lift_reservation paused in registry lookup")
        .expect("lookup entered channel");

    let mut deferred = collector.deferred_retires.subscribe();
    drop(switch);
    let _ = lookup_release_tx.send(());

    tokio::time::timeout(Duration::from_secs(5), deferred.wait_for(|&n| n >= 1))
        .await
        .expect("deferred push-only cleanup finished")
        .expect("deferred watch");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("sibling rank opens replacement events stream");

    let successor_roster = {
        let handles = collector.worker_handles.lock().await;
        let Some(Slot::Active(sub)) = handles.get(base) else {
            panic!("replacement events slot active");
        };
        sub.roster
            .upgrade()
            .expect("live roster")
            .load()
            .all()
            .iter()
            .map(object)
            .collect::<Vec<_>>()
    };
    assert_eq!(successor_roster, objects([&ranks[1]]));
    assert_eq!(collector.slot_ids(ranks[0].url()).await, (None, None));
    assert_eq!(
        (
            ranks[0].stall_reason(),
            rt0.engine_stalled(),
            rt0.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, false),
        "canceled retrying carrier switch must clear pushed_loads while preserving Wedged"
    );

    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt0.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &ranks[0],
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        ranks[0].stall_reason(),
        Some(StallReason::Wedged),
        "stale sweep must not convert Wedged to Unreachable after canceled retrying switch"
    );

    collector
        .retire_unstarted_stalls_async(&[Arc::clone(&ranks[0])])
        .await;
    assert_eq!(
        (
            ranks[0].stall_reason(),
            rt0.engine_stalled(),
            rt0.pushes_load_records(),
        ),
        (None, false, false),
        "terminal retirement must clear Wedged after retries exhaust"
    );
    collector.stop().await;
}

#[tokio::test]
async fn concurrent_events_and_loads_adds_do_not_restart_shared_stream_indefinitely() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://concurrent-events-loads-no-livelock:9000";
    let engine = ScriptedEngine::new(Script::Open);
    let host = Arc::new(RecordingHost::default());
    let registry = Arc::new(WorkerRegistry::new());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);

    let ranks = [
        engine.rank_worker(base, 0, 4),
        engine.rank_worker(base, 1, 4),
    ];
    for worker in &ranks {
        registry.register(Arc::clone(worker)).expect("register");
    }
    for worker in &ranks {
        collector
            .on_worker_added(worker, SubscriptionKind::Loads)
            .await;
    }
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("initial shared loads stream opens");

    let mut events_add = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Events));
    let mut loads_add = Box::pin(collector.on_worker_added(&ranks[0], SubscriptionKind::Loads));
    let mut events_done = false;
    let mut loads_done = false;
    let mut last_removing_id = None;

    tokio::time::timeout(Duration::from_secs(5), async {
        for turn in 1..=8 {
            while !events_done {
                poll_fn(|cx| {
                    if events_add.as_mut().poll(cx).is_ready() {
                        events_done = true;
                    }
                    Poll::Ready(())
                })
                .await;
                if events_done {
                    break;
                }
                let removing = match collector.worker_handles.lock().await.get(base) {
                    Some(Slot::Removing(res)) => Some(res.id),
                    _ => None,
                };
                if removing.is_some() && removing != last_removing_id {
                    last_removing_id = removing;
                    break;
                }
                tokio::task::yield_now().await;
            }
            if !loads_done {
                poll_fn(|cx| {
                    if loads_add.as_mut().poll(cx).is_ready() {
                        loads_done = true;
                    }
                    Poll::Ready(())
                })
                .await;
            }
            if turn == 1 {
                let handles = collector.worker_handles.lock().await;
                assert!(
                    matches!(
                        handles.get(base),
                        Some(Slot::Removing(res))
                            if Some(res.id) == last_removing_id && res.pending_loads.len() == 1
                    ),
                    "passive Loads waiter must register before the first reservation lifts"
                );
            }
            if events_done && loads_done {
                break;
            }
            assert!(
                turn < 8,
                "concurrent Events and Loads adds restarted shared stream indefinitely (calls={})",
                engine.calls().len()
            );
            wait_until("current reservation lifts", || {
                collector.worker_handles.try_lock().is_ok_and(|h| {
                    !matches!(h.get(base), Some(Slot::Removing(res)) if Some(res.id) == last_removing_id)
                })
            })
            .await;
        }
    })
    .await
    .expect("concurrent Events and Loads adds must terminate");

    assert!(
        loads_done,
        "promoted Loads waiter must return without re-registering"
    );
    assert!(events_done, "concurrent Events add must complete");
    wait_until("shared stream settles on Events for both ranks", || {
        collector.worker_handles.try_lock().is_ok_and(|h| {
            matches!(h.get(base), Some(Slot::Active(sub)) if sub.kind == SubscriptionKind::Events)
        })
    })
    .await;
    assert_eq!(reach(&collector, ranks[0].url()).await, objects(&ranks));
    assert!(
        engine.calls().len() <= 5,
        "expected bounded stream restarts, got {}",
        engine.calls().len()
    );
    let in_flight: usize = collector
        .worker_generations
        .lock()
        .by_url
        .get(ranks[0].url())
        .map_or(0, |v| v.iter().map(|e| e.adds_in_flight).sum());
    assert_eq!(in_flight, 0, "all adds must have exited worker_generations");
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retrying_add_waiting_on_carrier_teardown_clears_pushed_loads_and_preserves_wedged() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    #[derive(Clone, Copy, Debug)]
    enum CarrierStopOrder {
        BeforeDeliveryRelease,
        AfterDeliveryRelease,
    }

    for order in [
        CarrierStopOrder::BeforeDeliveryRelease,
        CarrierStopOrder::AfterDeliveryRelease,
    ] {
        let base = format!("grpc://retry-carrier-teardown-{order:?}:9000");
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (load_entered_tx, load_entered_rx) = oneshot::channel();
        let (load_release_tx, load_release_rx) = sync_mpsc::channel();
        let sink = GatedLoadSink::when(monitor, (load_entered_tx, load_release_rx), |r| {
            r.engine_silence_ms.is_some()
        });
        let (sink_entered_tx, sink_entered_rx) = oneshot::channel();
        let (sink_release_tx, sink_release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((sink_entered_tx, sink_release_rx));
        let stalled_batch = KvEventBatch {
            dp_rank: Some(1),
            load: Some(EngineLoad {
                running_requests: 1,
                load_only: true,
                engine_silence_ms: Some(5_000),
                engine_reports_steps: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(stalled_batch)]));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let rank0 = engine.rank_worker(&base, 0, 4);
        let rank1 = engine.rank_worker(&base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        seed_shared_slot(
            &collector,
            &base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1, SubscriptionKind::Loads),
            ],
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), load_entered_rx)
            .await
            .expect("stalled rank 1 delivery paused inside DeliveryGate")
            .expect("load entered channel");
        let rt1 = rank1.runtime_state().expect("runtime");

        {
            let mut stop1 = Box::pin(collector.stop_worker_stream(&rank1));
            poll_fn(|cx| {
                assert!(
                    stop1.as_mut().poll(cx).is_pending(),
                    "{order:?}: non-carrier stop waits on delivery drain"
                );
                Poll::Ready(())
            })
            .await;
        }

        let mut retry =
            Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Events));
        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "{order:?}: retrying add waits on rank 1 Leaving drain"
            );
            Poll::Ready(())
        })
        .await;

        let mut stop0 = Box::pin(collector.stop_worker_stream(&rank0));
        match order {
            CarrierStopOrder::BeforeDeliveryRelease => {
                poll_fn(|cx| {
                    assert!(
                        stop0.as_mut().poll(cx).is_pending(),
                        "{order:?}: carrier stop waits on gated sink teardown"
                    );
                    Poll::Ready(())
                })
                .await;
                let _ = load_release_tx.send(());
                tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
                    .await
                    .expect("carrier teardown entered GatedRestartSink")
                    .expect("sink entered channel");
                wait_until("rank 1 Leaving drains", || {
                    collector
                        .worker_handles
                        .try_lock()
                        .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
                })
                .await;
            }
            CarrierStopOrder::AfterDeliveryRelease => {
                let _ = load_release_tx.send(());
                wait_until("rank 1 Leaving drains while carrier still active", || {
                    collector
                        .worker_handles
                        .try_lock()
                        .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
                })
                .await;
                poll_fn(|cx| {
                    assert!(
                        stop0.as_mut().poll(cx).is_pending(),
                        "{order:?}: carrier stop waits on gated sink teardown"
                    );
                    Poll::Ready(())
                })
                .await;
                tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
                    .await
                    .expect("carrier teardown entered GatedRestartSink")
                    .expect("sink entered channel");
            }
        }

        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "{order:?}: retrying add waits on gated carrier Slot::Removing"
            );
            Poll::Ready(())
        })
        .await;

        assert_eq!(
            (
                rank1.stall_reason(),
                rt1.engine_stalled(),
                rt1.pushes_load_records(),
            ),
            (Some(StallReason::Wedged), true, false),
            "{order:?}: waiting on carrier teardown must clear pushed_loads while preserving Wedged"
        );

        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt1.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &rank1,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            rank1.stall_reason(),
            Some(StallReason::Wedged),
            "{order:?}: stale sweep while waiting on carrier teardown must not flip Wedged to Unreachable"
        );

        drop(retry);
        collector
            .retire_unstarted_stalls_async(&[Arc::clone(&rank1)])
            .await;
        assert_eq!(
            (
                rank1.stall_reason(),
                rt1.engine_stalled(),
                rt1.pushes_load_records(),
            ),
            (None, false, false),
            "{order:?}: terminal retirement must clear Wedged after retries exhaust"
        );

        let _ = sink_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), &mut stop0)
            .await
            .expect("carrier stop completes after sink release");
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceled_passive_loads_retries_compact_during_registration_and_keep_cleanup_obligation() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://compact-canceled-pending-loads:9000";
    let (sink_entered_tx, sink_entered_rx) = oneshot::channel();
    let (sink_release_tx, sink_release_rx) = sync_mpsc::channel();
    let host = GatedRestartHost::new((sink_entered_tx, sink_release_rx));
    let engine = ScriptedEngine::new(Script::Open);
    let registry = Arc::new(WorkerRegistry::new());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
        .await
        .expect("carrier events stream opens");

    let rt1 = rank1.runtime_state().expect("runtime");
    rt1.note_load_record();
    liveness::on_load_report(
        &rank1,
        Some(rt1.as_ref()),
        0,
        Some(Duration::from_secs(5)),
        true,
        None,
    );
    assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
    assert!(rt1.pushes_load_records());

    let mut stop0 = Box::pin(collector.stop_worker_stream(&rank0));
    poll_fn(|cx| {
        assert!(
            stop0.as_mut().poll(cx).is_pending(),
            "carrier stop waits on gated sink teardown"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), sink_entered_rx)
        .await
        .expect("carrier teardown entered GatedRestartSink")
        .expect("sink entered channel");

    for _ in 0..64 {
        let mut r0 = Box::pin(collector.on_worker_added_retrying(&rank0, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(r0.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(r0);

        let mut r1 = Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(r1.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(r1);
        tokio::task::yield_now().await;
    }

    {
        let temp = engine.rank_worker(base, 2, 4);
        registry.register(Arc::clone(&temp)).expect("register temp");
        let mut rt_add =
            Box::pin(collector.on_worker_added_retrying(&temp, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(rt_add.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(rt_add);
        registry.remove_by_url(temp.url());
    }
    tokio::task::yield_now().await;

    let mut live_r0 = Box::pin(collector.on_worker_added_retrying(&rank0, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(live_r0.as_mut().poll(cx).is_pending());
        Poll::Ready(())
    })
    .await;

    {
        let handles = collector.worker_handles.lock().await;
        let Some(Slot::Removing(res)) = handles.get(base) else {
            panic!("expected blocked Slot::Removing");
        };
        assert_eq!(
            res.pending_loads.len(),
            3,
            "compaction must keep at most one canceled entry per live worker plus active waiters"
        );
        let empty_models = res
            .pending_loads
            .iter()
            .filter(|p| p.model_id.is_empty())
            .count();
        assert_eq!(
            empty_models, 2,
            "compacted canceled entries must release their model_id strings"
        );
        let rank1_entries: Vec<_> = res
            .pending_loads
            .iter()
            .filter(|p| p.worker.upgrade().is_some_and(|w| Arc::ptr_eq(&w, &rank1)))
            .collect();
        assert_eq!(
            rank1_entries.len(),
            1,
            "rank 1 must depend solely on its single compacted entry"
        );
        assert!(
            rank1_entries[0].model_id.is_empty(),
            "rank 1's sole remaining entry must be the compacted canceled one"
        );
    }

    drop(live_r0);
    let _ = sink_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), &mut stop0)
        .await
        .expect("carrier stop completes after sink release");

    assert_eq!(
        (
            rank1.stall_reason(),
            rt1.engine_stalled(),
            rt1.pushes_load_records(),
        ),
        (Some(StallReason::Wedged), true, false),
        "retained cleanup obligation must clear pushed_loads on lift while preserving Wedged"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_canceled_retryable_switches_still_clear_late_in_flight_load_mark() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://two-canceled-retryable-switches:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (load_entered_tx, load_entered_rx) = oneshot::channel();
    let (load_release_tx, load_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (load_entered_tx, load_release_rx), |r| {
        r.running_requests == 2
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(0, 1)),
            Ok(load_of(0, 2)),
        ])),
    });
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let worker = engine.rank_worker(base, 0, 4);
    registry.register(Arc::clone(&worker)).expect("register");
    collector
        .on_worker_added(&worker, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), load_entered_rx)
        .await
        .expect("second Loads push paused inside GatedLoadSink")
        .expect("load entered channel");
    let rt = worker.runtime_state().expect("runtime");
    assert!(rt.pushes_load_records());

    let mut sw1 = Box::pin(collector.on_worker_added_retrying(&worker, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            sw1.as_mut().poll(cx).is_pending(),
            "first retryable switch waits on gated Loads teardown"
        );
        Poll::Ready(())
    })
    .await;

    let mut sw2 = Box::pin(collector.on_worker_added_retrying(&worker, SubscriptionKind::Events));
    {
        let _lock = collector.worker_handles.lock().await;
        poll_fn(|cx| {
            assert!(
                sw2.as_mut().poll(cx).is_pending(),
                "second retryable switch queues behind slot lock"
            );
            Poll::Ready(())
        })
        .await;
        drop(sw1);
    }

    poll_fn(|cx| {
        assert!(
            sw2.as_mut().poll(cx).is_pending(),
            "second retryable switch waits on Slot::Removing"
        );
        Poll::Ready(())
    })
    .await;
    drop(sw2);

    let _ = load_release_tx.send(());
    wait_until("gated Loads reservation lifts", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(base).is_none())
    })
    .await;

    assert!(
        !rt.pushes_load_records(),
        "late in-flight Loads push must still be cleared after both retryable switches cancel"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &worker,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        worker.stall_reason(),
        None,
        "canceled retryable switches must not leave pushed_loads set to cause a false Unreachable veto"
    );
    collector.stop().await;
}

#[tokio::test]
async fn aborted_task_before_fallback_lift_still_promotes_live_loads_waiter() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    #[derive(Default)]
    struct LoadAndConnectSink {
        connected: parking_lot::Mutex<Vec<usize>>,
        records: parking_lot::Mutex<Vec<(usize, i32, u32)>>,
    }

    impl LoadAndConnectSink {
        fn clear(&self) {
            self.connected.lock().clear();
            self.records.lock().clear();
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
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.connected.lock().push(object(worker));
        }
    }

    let base = "grpc://aborted-task-promotes-live-waiter:9000";
    let engine = FedEngine::default();
    let registry = Arc::new(WorkerRegistry::new());
    let collector = new_collector();
    collector.set_worker_registry(&registry);
    let sink = Arc::new(LoadAndConnectSink::default());
    collector.set_load_sink(&sink);

    let rank0 = engine.rank(base, 0);
    let rank1 = engine.rank(base, 1);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    collector
        .on_worker_added(&rank0, SubscriptionKind::Loads)
        .await;
    wait_until("initial shared loads stream opens", || {
        engine.calls() == 1 && !sink.connected.lock().is_empty()
    })
    .await;

    sink.clear();
    engine.set_cached(&[(0, 77), (1, 88)]);
    let sub = {
        let mut handles = collector.worker_handles.lock().await;
        KvEventCollector::begin_removal(&mut handles, &collector.start(), base)
            .expect("active subscription")
    };

    let mut loads_add = Box::pin(collector.on_worker_added(&rank1, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            loads_add.as_mut().poll(cx).is_pending(),
            "live Loads waiter registers on Slot::Removing and waits on done"
        );
        Poll::Ready(())
    })
    .await;

    {
        let mut handles = collector.worker_handles.lock().await;
        sub.handle.abort();
        let _ = sub.handle.await;

        // Task aborted so `done` is already closed while fallback lift holds the slot lock.
        poll_fn(|cx| {
            assert!(
                loads_add.as_mut().poll(cx).is_pending(),
                "woken Loads waiter must wait for slot lock without canceling its token"
            );
            Poll::Ready(())
        })
        .await;

        KvEventCollector::lift_reservation(&mut handles, &collector.start(), base, sub.id);
    }

    wait_until(
        "successor stream connects and delivers cached sibling record before waiter resumes",
        || engine.calls() == 2 && sink.records.lock().contains(&(object(&rank0), 0, 77)),
    )
    .await;

    let connected = sink.connected.lock().clone();
    assert!(
        connected.contains(&object(&rank1)),
        "live Loads waiter must stay promoted across aborted task fallback lift and receive stream_connected: {connected:?}"
    );
    let got = sink.records.lock().clone();
    assert!(
        got.contains(&(object(&rank1), 1, 88)),
        "live Loads waiter must receive first cached load on successor stream: {got:?}"
    );

    tokio::time::timeout(Duration::from_secs(5), loads_add)
        .await
        .expect("promoted Loads waiter completes");
    assert_eq!(
        reach(&collector, rank0.url()).await,
        objects(&[Arc::clone(&rank0), Arc::clone(&rank1)])
    );
    let in_flight: usize = collector
        .worker_generations
        .lock()
        .by_url
        .get(rank1.url())
        .map_or(0, |v| v.iter().map(|e| e.adds_in_flight).sum());
    assert_eq!(in_flight, 0, "promoted waiter must exit worker_generations");
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unrelated_zmq_reservation_lift_keeps_fresh_grpc_push_across_active_member_drain() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct DualGateLoadSink {
        monitor: Arc<WorkerMonitor>,
        zmq_gate: parking_lot::Mutex<Option<RemoveGate>>,
        grpc_gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl PushedLoadSink for DualGateLoadSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            let gate = match record.running_requests {
                10 => self.zmq_gate.lock().take(),
                20 => self.grpc_gate.lock().take(),
                _ => None,
            };
            if let Some((entered, release)) = gate {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    let base = "grpc://zmq-lift-keeps-grpc-push:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (zmq_entered_tx, zmq_entered_rx) = oneshot::channel();
    let (zmq_release_tx, zmq_release_rx) = sync_mpsc::channel();
    let (grpc_entered_tx, grpc_entered_rx) = oneshot::channel();
    let (grpc_release_tx, grpc_release_rx) = sync_mpsc::channel();
    let sink = Arc::new(DualGateLoadSink {
        monitor,
        zmq_gate: parking_lot::Mutex::new(Some((zmq_entered_tx, zmq_release_rx))),
        grpc_gate: parking_lot::Mutex::new(Some((grpc_entered_tx, grpc_release_rx))),
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 15)),
            Ok(load_of(1, 20)),
        ])),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 5)),
            Ok(load_of(1, 10)),
        ])),
    });
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank1_zmq = zmq_scripted_rank(&engine, base, 1, 4);
    let url1 = rank1_zmq.url().to_string();
    registry
        .register(Arc::clone(&rank1_zmq))
        .expect("register rank1 zmq");
    collector
        .on_worker_added(&rank1_zmq, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), zmq_entered_rx)
        .await
        .expect("ZMQ load paused inside gate")
        .expect("zmq entered channel");

    {
        let mut stop_zmq = Box::pin(collector.stop_worker_stream(&rank1_zmq));
        poll_fn(|cx| {
            assert!(
                stop_zmq.as_mut().poll(cx).is_pending(),
                "ZMQ rank stop waits on gated load drain"
            );
            Poll::Ready(())
        })
        .await;
    }

    let rank0_grpc = engine.rank_worker(base, 0, 4);
    let rank1_grpc = engine.rank_worker(base, 1, 4);
    registry
        .register(Arc::clone(&rank0_grpc))
        .expect("register rank0 grpc");
    registry.register_or_replace(Arc::clone(&rank1_grpc));
    let rt1 = rank1_grpc.runtime_state().expect("rank1 runtime");

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0_grpc, SubscriptionKind::Events),
            (&rank1_grpc, SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), grpc_entered_rx)
        .await
        .expect("gRPC in-flight load paused inside DeliveryGate")
        .expect("grpc entered channel");

    let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
    let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

    {
        let mut sw1 =
            Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                sw1.as_mut().poll(cx).is_pending(),
                "switch to Loads waits on gated remove_member_count"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
            .await
            .expect("remove_member_count entered")
            .expect("remove entered channel");
        assert!(
            rt1.pushes_load_records(),
            "earlier ungated load must set pushed_loads before dropping sw1"
        );
    }
    assert!(
        !rt1.pushes_load_records(),
        "canceled switch clears pushed_loads before fresh gRPC load lands"
    );
    {
        let handles = collector.worker_handles.lock().await;
        let Some(Slot::Removing(res)) = handles.get(&url1) else {
            panic!("ZMQ reservation must still be draining");
        };
        assert!(
            res.forget_loads.iter().any(|(u, w, retire_stall)| {
                u == &url1
                    && !*retire_stall
                    && w.upgrade().is_some_and(|w| Arc::ptr_eq(&w, &rank1_grpc))
            }),
            "canceled switch must queue replacement push-only reset on ZMQ reservation"
        );
    }

    let mut retry =
        Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "retrying switch waits on active gRPC stream's member drain"
        );
        Poll::Ready(())
    })
    .await;

    let _ = grpc_release_tx.send(());
    wait_until("fresh gRPC in-flight load marks pushed_loads", || {
        rt1.pushes_load_records()
    })
    .await;

    let _ = zmq_release_tx.send(());
    wait_until("unrelated ZMQ reservation lifts", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(&url1).is_none())
    })
    .await;

    let _ = rm_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), retry)
        .await
        .expect("retry rejoins active gRPC stream");

    assert!(
        rt1.pushes_load_records(),
        "unrelated ZMQ lift must not erase fresh gRPC pushed_loads mark across active stream's member drain"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt1.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1_grpc,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1_grpc.stall_reason(),
        Some(StallReason::Unreachable),
        "stale detection must remain armed after rejoining active gRPC stream"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_exit_does_not_suppress_while_stream_reset_when_carrier_stops() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://at-exit-preserves-while-stream:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (load_entered_tx, load_entered_rx) = oneshot::channel();
    let (load_release_tx, load_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (load_entered_tx, load_release_rx), |r| {
        r.running_requests == 10
    });
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 10))]),
        Script::Open,
    ]));
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    let rt1 = rank1.runtime_state().expect("rank1 runtime");

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0, SubscriptionKind::Events),
            (&rank1, SubscriptionKind::Loads),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), load_entered_rx)
        .await
        .expect("non-carrier delivery paused inside DeliveryGate")
        .expect("load entered channel");

    let mut sw1 = Box::pin(collector.on_worker_added(&rank1, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            sw1.as_mut().poll(cx).is_pending(),
            "normal Loads->Events switch awaits Leaving"
        );
        Poll::Ready(())
    })
    .await;

    let mut retry = Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Events));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "overlapping retry awaits Leaving"
        );
        Poll::Ready(())
    })
    .await;

    drop(sw1);
    {
        let handles = collector.worker_handles.lock().await;
        assert!(
            handles.leaving.get(rank1.url()).is_some_and(|list| {
                list.iter().any(|e| {
                    e.forget_loads.iter().any(|(w, retire_stall)| {
                        !*retire_stall && w.upgrade().is_some_and(|w| Arc::ptr_eq(&w, &rank1))
                    })
                })
            }),
            "canceling normal switch must queue push-only reset on Leaving"
        );
    }

    let _ = load_release_tx.send(());
    wait_until("non-carrier delivery drain finishes", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| !h.leaving.contains_key(rank1.url()))
    })
    .await;

    collector.stop_worker_stream(&rank0).await;
    assert!(
        !rt1.pushes_load_records(),
        "stopping carrier must flush deferred WhileStream reset even when AtExit was set"
    );

    tokio::time::timeout(Duration::from_secs(5), retry)
        .await
        .expect("retry opens replacement stream");
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("replacement silent Events stream opens");

    assert!(
        !rt1.pushes_load_records(),
        "rejoin onto silent replacement stream must not retain dead stream's pushed_loads mark"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt1.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1.stall_reason(),
        None,
        "stale sweep must not falsely mark rank1 Unreachable after carrier stop"
    );
    collector.stop().await;
}

#[tokio::test]
async fn sole_retryable_loads_waiter_canceling_after_fallback_lift_clears_pushed_loads() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://sole-retryable-waiter-fallback-lift:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![Ok(load_of(0, 1))])),
    });
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let old_w = engine.rank_worker(base, 0, 4);
    registry.register(Arc::clone(&old_w)).expect("register old");
    let rt = old_w.runtime_state().expect("runtime");
    collector
        .on_worker_added(&old_w, SubscriptionKind::Loads)
        .await;
    wait_until("old worker receives initial load record", || {
        rt.pushes_load_records()
    })
    .await;

    let sub = {
        let mut handles = collector.worker_handles.lock().await;
        let left = handles.leave(base, old_w.url()).map(|m| (old_w.url(), m));
        match KvEventCollector::settle(&mut handles, &collector.start(), base, left, None) {
            Settled::Stop(sub) => sub,
            _ => panic!("leaving sole Loads worker must create Slot::Removing reservation"),
        }
    };

    let new_w = engine.rank_worker(base, 0, 4);
    registry.register_or_replace(Arc::clone(&new_w));
    assert!(Arc::ptr_eq(&rt, &new_w.runtime_state().expect("new rt")));
    assert!(rt.pushes_load_records());

    let mut retry = Box::pin(collector.on_worker_added_retrying(&new_w, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "sole replacement retry registers WAITING token on Slot::Removing"
        );
        Poll::Ready(())
    })
    .await;

    {
        let mut handles = collector.worker_handles.lock().await;
        sub.handle.abort();
        let _ = sub.handle.await;

        poll_fn(|cx| {
            assert!(
                retry.as_mut().poll(cx).is_pending(),
                "polled retry wakes after abort and blocks on slot lock with token still WAITING"
            );
            Poll::Ready(())
        })
        .await;

        KvEventCollector::lift_reservation(&mut handles, &collector.start(), base, sub.id);
    }

    drop(retry);

    assert!(
        !rt.pushes_load_records(),
        "canceling unpromoted sole retryable Loads waiter after fallback lift must clear pushed_loads"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &new_w,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        new_w.stall_reason(),
        None,
        "stale sweep must not falsely mark unjoined replacement Unreachable"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseded_zmq_delivery_during_grpc_member_drain_does_not_mark_silent_grpc_replacement() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://superseded-zmq-silent-grpc:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (zmq_entered_tx, zmq_entered_rx) = oneshot::channel();
    let (zmq_release_tx, zmq_release_rx) = sync_mpsc::channel();
    let sink = GatedLoadSink::when(monitor, (zmq_entered_tx, zmq_release_rx), |r| {
        r.running_requests == 10
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Open),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 5)),
            Ok(load_of(1, 10)),
        ])),
    });
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank1_zmq = zmq_scripted_rank(&engine, base, 1, 4);
    let url1 = rank1_zmq.url().to_string();
    registry
        .register(Arc::clone(&rank1_zmq))
        .expect("register rank1 zmq");
    collector
        .on_worker_added(&rank1_zmq, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), zmq_entered_rx)
        .await
        .expect("ZMQ load paused inside gate")
        .expect("zmq entered channel");

    {
        let mut stop_zmq = Box::pin(collector.stop_worker_stream(&rank1_zmq));
        poll_fn(|cx| {
            assert!(
                stop_zmq.as_mut().poll(cx).is_pending(),
                "ZMQ rank stop waits on gated load drain"
            );
            Poll::Ready(())
        })
        .await;
    }

    assert!(
        rank1_zmq
            .runtime_state()
            .expect("rank1 zmq runtime")
            .pushes_load_records(),
        "earlier ungated ZMQ load sets pushed_loads before incompatible replacement"
    );

    let rank0_grpc = engine.rank_worker(base, 0, 4);
    let rank1_grpc = engine.rank_worker(base, 1, 4);
    registry
        .register(Arc::clone(&rank0_grpc))
        .expect("register rank0 grpc");
    registry.register_or_replace(Arc::clone(&rank1_grpc));
    let rt1 = rank1_grpc.runtime_state().expect("rank1 runtime");
    assert!(
        !rt1.pushes_load_records(),
        "incompatible ZMQ-to-gRPC replacement clears prior ZMQ pushed_loads"
    );

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0_grpc, SubscriptionKind::Events),
            (&rank1_grpc, SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("shared gRPC Events stream subscribes before switching rank1");

    let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
    let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

    {
        let mut sw1 =
            Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                sw1.as_mut().poll(cx).is_pending(),
                "switch to Loads waits on gated remove_member_count"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
            .await
            .expect("remove_member_count entered")
            .expect("remove entered channel");
    }
    assert!(
        !rt1.pushes_load_records(),
        "pushed_loads stays clear before superseded ZMQ load releases"
    );

    let mut retry =
        Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "retrying switch waits on active gRPC stream's member drain"
        );
        Poll::Ready(())
    })
    .await;

    let _ = zmq_release_tx.send(());
    wait_until("superseded ZMQ reservation lifts", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(&url1).is_none())
    })
    .await;

    let _ = rm_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), retry)
        .await
        .expect("retry rejoins silent gRPC stream");

    assert!(
        !rt1.pushes_load_records(),
        "superseded ZMQ delivery must not leave pushed_loads set on silent gRPC replacement"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt1.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1_grpc,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1_grpc.stall_reason(),
        None,
        "silent gRPC replacement must not falsely become Unreachable from superseded ZMQ delivery"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseded_zmq_paused_after_handle_check_does_not_overwrite_fresh_grpc_mark() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct ArmBeforeMarkSink {
        monitor: Arc<WorkerMonitor>,
        mark_gate: parking_lot::Mutex<Option<RemoveGate>>,
        grpc_gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl PushedLoadSink for ArmBeforeMarkSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            match record.running_requests {
                10 => {
                    if let Some((entered, release)) = self.mark_gate.lock().take() {
                        *self.monitor.before_load_mark.lock() =
                            Some((Arc::as_ptr(worker).addr(), entered, release));
                    }
                }
                20 => {
                    if let Some((entered, release)) = self.grpc_gate.lock().take() {
                        let _ = entered.send(());
                        let _ = release.recv();
                    }
                }
                _ => {}
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    let base = "grpc://zmq-after-check-keeps-grpc-mark:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (mark_entered_tx, mark_entered_rx) = oneshot::channel();
    let (mark_release_tx, mark_release_rx) = sync_mpsc::channel();
    let (grpc_entered_tx, grpc_entered_rx) = oneshot::channel();
    let (grpc_release_tx, grpc_release_rx) = sync_mpsc::channel();
    let sink = Arc::new(ArmBeforeMarkSink {
        monitor,
        mark_gate: parking_lot::Mutex::new(Some((mark_entered_tx, mark_release_rx))),
        grpc_gate: parking_lot::Mutex::new(Some((grpc_entered_tx, grpc_release_rx))),
    });
    let engine = ScriptedEngine::new(Script::Split {
        events: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 15)),
            Ok(load_of(1, 20)),
        ])),
        loads: Box::new(Script::StreamOpen(vec![
            Ok(load_of(1, 5)),
            Ok(load_of(1, 10)),
        ])),
    });
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank0_grpc = engine.rank_worker(base, 0, 4);
    let rank1_zmq = zmq_scripted_rank(&engine, base, 1, 4);
    let rank1_grpc = engine.rank_worker(base, 1, 4);
    let url1 = rank1_zmq.url().to_string();
    registry
        .register(Arc::clone(&rank0_grpc))
        .expect("register rank0 grpc");
    registry
        .register(Arc::clone(&rank1_zmq))
        .expect("register rank1 zmq");
    collector
        .on_worker_added(&rank1_zmq, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), mark_entered_rx)
        .await
        .expect("ZMQ load paused after handle check before note_load_record")
        .expect("mark entered channel");

    {
        let mut stop_zmq = Box::pin(collector.stop_worker_stream(&rank1_zmq));
        poll_fn(|cx| {
            assert!(
                stop_zmq.as_mut().poll(cx).is_pending(),
                "ZMQ rank stop waits on DeliveryGate while paused before mark write"
            );
            Poll::Ready(())
        })
        .await;
    }

    let (replace_done_tx, replace_done_rx) = sync_mpsc::channel();
    let replace_thread = std::thread::spawn({
        let registry = Arc::clone(&registry);
        let rank1_grpc = Arc::clone(&rank1_grpc);
        move || {
            registry.register_or_replace(rank1_grpc);
            let _ = replace_done_tx.send(());
        }
    });
    let replaced_early = replace_done_rx
        .recv_timeout(Duration::from_millis(50))
        .is_ok();
    if !replaced_early {
        let _ = mark_release_tx.send(());
        replace_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replacement completes once ZMQ mark write releases");
    }
    replace_thread.join().expect("replace thread");
    let rt1 = rank1_grpc.runtime_state().expect("rank1 runtime");

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0_grpc, SubscriptionKind::Events),
            (&rank1_grpc, SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), grpc_entered_rx)
        .await
        .expect("gRPC in-flight load paused inside DeliveryGate")
        .expect("grpc entered channel");

    let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
    let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

    {
        let mut sw1 =
            Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                sw1.as_mut().poll(cx).is_pending(),
                "switch to Loads waits on gated remove_member_count"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
            .await
            .expect("remove_member_count entered")
            .expect("remove entered channel");
        assert!(
            rt1.pushes_load_records(),
            "earlier ungated gRPC load sets pushed_loads before dropping sw1"
        );
    }
    assert!(
        !rt1.pushes_load_records(),
        "canceled switch clears pushed_loads before fresh gRPC load lands"
    );

    let mut retry =
        Box::pin(collector.on_worker_added_retrying(&rank1_grpc, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            retry.as_mut().poll(cx).is_pending(),
            "retrying switch waits on active gRPC stream's member drain"
        );
        Poll::Ready(())
    })
    .await;

    let _ = grpc_release_tx.send(());
    wait_until("fresh gRPC in-flight load marks pushed_loads", || {
        rt1.pushes_load_records()
    })
    .await;

    if replaced_early {
        let _ = mark_release_tx.send(());
    }
    wait_until("ZMQ reservation lifts", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(&url1).is_none())
    })
    .await;

    let _ = rm_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), retry)
        .await
        .expect("retry rejoins active gRPC stream");

    assert!(
        rt1.pushes_load_records(),
        "superseded ZMQ delivery paused after handle check must not overwrite fresh gRPC mark"
    );
    assert!(
        !replaced_early,
        "replacement must serialize with handle validation and load-mark write"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt1.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1_grpc,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1_grpc.stall_reason(),
        Some(StallReason::Unreachable),
        "stale detection must remain armed after rejoining active gRPC stream"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseded_zmq_delivery_paused_after_gate_enter_does_not_clear_replacement_transport_failure(
) {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let base = "grpc://zmq-after-gate-keeps-transport-failure:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(load_of(1, 10))]),
        Script::Refuse(Status::unavailable("engine down")),
        Script::Open,
    ]));
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);

    let rank0_grpc = engine.rank_worker(base, 0, 4);
    let rank1_zmq = zmq_scripted_rank(&engine, base, 1, 4);
    let rank1_grpc = engine.rank_worker(base, 1, 4);
    let url1 = rank1_zmq.url().to_string();
    registry
        .register(Arc::clone(&rank0_grpc))
        .expect("register rank0 grpc");
    registry
        .register(Arc::clone(&rank1_zmq))
        .expect("register rank1 zmq");

    let (gate_entered_tx, gate_entered_rx) = oneshot::channel();
    let (gate_release_tx, gate_release_rx) = sync_mpsc::channel();
    AFTER_GATE_ENTER.lock().push((
        Arc::as_ptr(&rank1_zmq).addr(),
        gate_entered_tx,
        gate_release_rx,
    ));

    collector
        .on_worker_added(&rank1_zmq, SubscriptionKind::Loads)
        .await;
    tokio::time::timeout(Duration::from_secs(5), gate_entered_rx)
        .await
        .expect("ZMQ first delivery paused right after gate.enter()")
        .expect("gate entered channel");

    {
        let mut stop_zmq = Box::pin(collector.stop_worker_stream(&rank1_zmq));
        poll_fn(|cx| {
            assert!(
                stop_zmq.as_mut().poll(cx).is_pending(),
                "ZMQ stop waits on DeliveryGate"
            );
            Poll::Ready(())
        })
        .await;
    }

    registry.register_or_replace(Arc::clone(&rank1_grpc));
    let rt1 = rank1_grpc.runtime_state().expect("rank1 runtime");

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0_grpc, SubscriptionKind::Events),
            (&rank1_grpc, SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(3))
        .await
        .expect("gRPC replacement hits Unavailable then reconnects silently");
    assert!(
        rt1.transport_failure_pending(),
        "gRPC Unavailable must record pending transport failure"
    );
    assert!(
        !rt1.pushes_load_records(),
        "silent replacement has no pushed_loads mark"
    );

    let _ = gate_release_tx.send(());
    wait_until("superseded ZMQ reservation lifts", || {
        collector
            .worker_handles
            .try_lock()
            .is_ok_and(|h| h.get(&url1).is_none())
    })
    .await;

    assert!(
        rt1.transport_failure_pending(),
        "superseded ZMQ delivery must not clear replacement's pending transport failure"
    );
    assert!(
        !rt1.pushes_load_records(),
        "superseded ZMQ delivery must not mark replacement's pushed_loads"
    );
    let stall = Duration::from_millis(1);
    wait_until("contact ages past stall threshold", || {
        rt1.contact_age() >= stall
    })
    .await;
    liveness::sweep_with(
        &rank1_grpc,
        stall,
        Duration::from_secs(60),
        Duration::from_secs(60),
    );
    assert_eq!(
        rank1_grpc.stall_reason(),
        Some(StallReason::Unreachable),
        "silent replacement after Unavailable must be swept Unreachable"
    );
    collector.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overlapping_retry_clears_pre_leave_push_mark_across_gated_removal() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for queue_behind_lock in [true, false] {
        let base = if queue_behind_lock {
            "grpc://retry-behind-lock-clears-pre-leave:9000"
        } else {
            "grpc://retry-on-leaving-clears-pre-leave:9000"
        };
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(load_of(1, 5))]));
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let rank0 = engine.rank_worker(base, 0, 4);
        let rank1 = engine.rank_worker(base, 1, 4);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        let rt1 = rank1.runtime_state().expect("rank1 runtime");

        seed_shared_slot(
            &collector,
            base,
            &[
                (&rank0, SubscriptionKind::Events),
                (&rank1, SubscriptionKind::Events),
            ],
        )
        .await;
        wait_until("non-carrier pre-leave load marks pushed_loads", || {
            rt1.pushes_load_records()
        })
        .await;
        rt1.note_engine_stall(true);
        rank1.set_stall(Some(StallReason::Wedged));

        let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
        let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
        *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

        let mut sw1 = Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
        poll_fn(|cx| {
            assert!(
                sw1.as_mut().poll(cx).is_pending(),
                "first retryable switch awaits gated remove_member_count"
            );
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
            .await
            .expect("remove_member_count entered")
            .expect("remove entered channel");

        let mut retry2 =
            Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
        if queue_behind_lock {
            let slot_guard = collector.worker_handles.lock().await;
            poll_fn(|cx| {
                assert!(
                    retry2.as_mut().poll(cx).is_pending(),
                    "overlapping retry queues behind slot lock"
                );
                Poll::Ready(())
            })
            .await;
            drop(sw1);
            drop(slot_guard);
            poll_fn(|cx| {
                assert!(
                    retry2.as_mut().poll(cx).is_pending(),
                    "overlapping retry flushes deferred reset and awaits Leaving"
                );
                Poll::Ready(())
            })
            .await;
        } else {
            poll_fn(|cx| {
                assert!(
                    retry2.as_mut().poll(cx).is_pending(),
                    "overlapping retry awaits Leaving before sw1 drops"
                );
                Poll::Ready(())
            })
            .await;
            drop(sw1);
        }

        assert!(
            !rt1.pushes_load_records(),
            "queue_behind_lock={queue_behind_lock}: canceling first retry must clear pre-leave pushed_loads mark"
        );
        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt1.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &rank1,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        assert_eq!(
            rank1.stall_reason(),
            Some(StallReason::Wedged),
            "queue_behind_lock={queue_behind_lock}: stale sweep while off-roster must not convert Wedged to Unreachable"
        );

        drop(retry2);
        collector
            .retire_unstarted_stalls_async(&[Arc::clone(&rank1)])
            .await;
        assert_eq!(
            (
                rank1.stall_reason(),
                rt1.engine_stalled(),
                rt1.pushes_load_records()
            ),
            (None, false, false),
            "queue_behind_lock={queue_behind_lock}: terminal retirement must clear Wedged cleanly"
        );

        let _ = rm_release_tx.send(());
        collector.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn overlapping_retry_preserves_fresh_in_flight_delivery_after_pre_leave_demotion() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    struct TrackedGateSink {
        monitor: Arc<WorkerMonitor>,
        gate: parking_lot::Mutex<Option<RemoveGate>>,
        fresh_done: Arc<AtomicBool>,
    }

    impl PushedLoadSink for TrackedGateSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            let is_fresh = record.running_requests == 10;
            if is_fresh {
                if let Some((entered, release)) = self.gate.lock().take() {
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            }
            Arc::clone(&self.monitor).push_load(worker, dp_rank, record, received_at);
            if is_fresh {
                self.fresh_done.store(true, Ordering::Release);
            }
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.monitor.stream_connected(worker);
        }
    }

    let base = "grpc://retry-keeps-fresh-after-demote:9000";
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let (load_entered_tx, load_entered_rx) = oneshot::channel();
    let (load_release_tx, load_release_rx) = sync_mpsc::channel();
    let fresh_done = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(TrackedGateSink {
        monitor,
        gate: parking_lot::Mutex::new(Some((load_entered_tx, load_release_rx))),
        fresh_done: Arc::clone(&fresh_done),
    });
    let engine = ScriptedEngine::new(Script::StreamOpen(vec![
        Ok(load_of(1, 5)),
        Ok(load_of(1, 10)),
    ]));
    let host = Arc::new(RecordingHost::default());
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&sink);

    let rank0 = engine.rank_worker(base, 0, 4);
    let rank1 = engine.rank_worker(base, 1, 4);
    registry.register(Arc::clone(&rank0)).expect("register r0");
    registry.register(Arc::clone(&rank1)).expect("register r1");
    let rt1 = rank1.runtime_state().expect("rank1 runtime");

    seed_shared_slot(
        &collector,
        base,
        &[
            (&rank0, SubscriptionKind::Events),
            (&rank1, SubscriptionKind::Events),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), load_entered_rx)
        .await
        .expect("fresh in-flight load paused inside DeliveryGate")
        .expect("load entered channel");
    assert!(
        rt1.pushes_load_records(),
        "pre-leave ungated load sets pushed_loads"
    );

    let (rm_entered_tx, rm_entered_rx) = oneshot::channel();
    let (rm_release_tx, rm_release_rx) = sync_mpsc::channel();
    *host.remove_gate.lock() = Some((rm_entered_tx, rm_release_rx));

    let mut sw1 = Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
    poll_fn(|cx| {
        assert!(
            sw1.as_mut().poll(cx).is_pending(),
            "first switch awaits gated remove_member_count"
        );
        Poll::Ready(())
    })
    .await;
    tokio::time::timeout(Duration::from_secs(5), rm_entered_rx)
        .await
        .expect("remove_member_count entered")
        .expect("remove entered channel");

    // Release the fresh in-flight delivery AFTER rank1 left the roster and BEFORE sw1 cancels.
    let _ = load_release_tx.send(());
    wait_until("fresh in-flight delivery completes push_load", || {
        fresh_done.load(Ordering::Acquire)
    })
    .await;

    let mut retry2 = Box::pin(collector.on_worker_added_retrying(&rank1, SubscriptionKind::Loads));
    let slot_guard = collector.worker_handles.lock().await;
    poll_fn(|cx| {
        assert!(
            retry2.as_mut().poll(cx).is_pending(),
            "overlapping retry queues behind slot lock"
        );
        Poll::Ready(())
    })
    .await;
    drop(sw1);
    drop(slot_guard);
    poll_fn(|cx| {
        assert!(
            retry2.as_mut().poll(cx).is_pending(),
            "overlapping retry awaits Leaving"
        );
        Poll::Ready(())
    })
    .await;

    let _ = rm_release_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), retry2)
        .await
        .expect("retry2 rejoins active stream");

    assert!(
        rt1.pushes_load_records(),
        "fresh post-leave in-flight delivery must remain armed across overlapping retry cancel"
    );
    let stale = Duration::from_millis(1);
    wait_until("contact ages past stale threshold", || {
        rt1.contact_age() >= stale
    })
    .await;
    liveness::sweep_with(
        &rank1,
        Duration::from_secs(60),
        Duration::from_secs(60),
        stale,
    );
    assert_eq!(
        rank1.stall_reason(),
        Some(StallReason::Unreachable),
        "stale detection must remain armed from the fresh post-leave delivery"
    );
    collector.stop().await;
}
