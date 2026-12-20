//! The collector's cases of the stream that several workers share: the rank
//! workers of one engine that ask for its load records.

use std::{collections::HashMap, sync::atomic::AtomicUsize, time::Instant};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tonic::Status;

use super::*;
use crate::{
    common_proto::EngineLoad,
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    kv_events::stats::KvBatchDisposition,
    test_support::{no_health_check, Script, ScriptedEngine},
    worker::{ProfileOptions, WorkerLoadResponse},
};

/// An engine whose streams of load records a case feeds. An open stream
/// takes each record sent, or those of the one rank its call named.
#[derive(Clone, Debug, Default)]
struct FedEngine(Arc<Fed>);

#[derive(Debug, Default)]
struct Fed {
    streams: parking_lot::Mutex<Vec<(Option<usize>, mpsc::UnboundedSender<KvEventBatch>)>>,
    calls: AtomicUsize,
}

impl FedEngine {
    /// The worker of `rank` of the four of this engine, at `base`.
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

    fn calls(&self) -> usize {
        self.0.calls.load(Ordering::Relaxed)
    }

    /// The streams still open: one whose reader is gone is closed.
    fn open(&self) -> usize {
        let mut streams = self.0.streams.lock();
        streams.retain(|(_, stream)| !stream.is_closed());
        streams.len()
    }

    /// `rank`'s load record on every open stream that carries the rank.
    fn send(&self, rank: i32, running: u32) {
        let batch = load_of(rank, running);
        for (only, stream) in self.0.streams.lock().iter() {
            if only.is_none_or(|only| i32::try_from(only) == Ok(rank)) {
                let _ = stream.send(batch.clone());
            }
        }
    }
}

/// A batch of a load record alone: `rank`'s, of `running` requests.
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
        self.0.streams.lock().push((only, stream));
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
        Err("the fed engine speaks gRPC".into())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// A worker object's address: what tells it from another under its URL.
fn object(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).addr()
}

/// A load sink that notes each record: the worker object it reaches, the
/// rank and the running requests.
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

/// Wait for `count` records to have reached the sink, and return them.
async fn records(reached: &Reached, count: usize) -> Vec<(usize, i32, u32)> {
    wait_until("the records reach the sink", || {
        reached.records().len() >= count
    })
    .await;
    reached.records()
}

/// The worker objects that the stream of `url`'s slot reaches, in order.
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

/// The objects of `workers`, in the order of [`reach`].
fn objects<'a>(workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>) -> Vec<usize> {
    let mut objects: Vec<_> = workers.into_iter().map(object).collect();
    objects.sort_unstable();
    objects
}

/// A collector, the engine its workers connect to, the workers added for
/// the engine's load records, and a load sink that notes what reaches them.
struct Bed {
    collector: KvEventCollector<RecordingHost>,
    engine: FedEngine,
    reached: Arc<Reached>,
    ranks: Vec<Arc<dyn Worker>>,
}

impl Bed {
    /// The bed with the first `ranks` of the engine at `base` added, once a
    /// stream of the engine is open.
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
        // Every task that was to subscribe has had its turn.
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

    /// Whether `worker` carries a stream: a stream's counters are its own.
    fn carries(worker: &Arc<dyn Worker>) -> bool {
        let state = worker.runtime_state();
        state.is_some_and(|state| state.kv_event_totals().is_some())
    }
}

/// The four rank workers of an engine share one stream of its load records:
/// one subscribe call, each record received once, and each rank's record at
/// its own worker.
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

/// A rank that registers while its engine's stream runs is reached by it
/// with no second stream, though the stream began with one rank: its call
/// named no rank.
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

/// A rank's removal returns only once the stream that reaches the rank has
/// ended, whoever told it to stop: here the carrier's removal, still
/// waiting. No record reaches the rank after that.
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

/// The worker that carries the stream leaves: the stream starts again,
/// carried by the lowest rank left, and reaches the ranks that are left.
/// The old stream's end releases the worker.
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

    // The ranks left leave together, as a host removes an engine's workers:
    // the engine's slot stands empty, and no stream started for the last.
    let removals = bed.ranks.iter().map(|worker| worker.url());
    futures::future::join_all(removals.map(|url| bed.collector.on_worker_removed(url))).await;
    let tasks = bed.collector.worker_handles.lock().await.values().count();
    assert_eq!(tasks, 0, "no slot holds a task");
    assert_eq!((bed.engine.calls(), bed.engine.open()), (2, 0));
}

/// The end of a stream starts the next with nobody waiting for it: a
/// removal dropped in its wait (a registry's removal step runs under a
/// timeout) leaves the start to the old task's own exit.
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

/// An add dropped while it waits for the stream it replaces to end (a host
/// may run it under a timeout) files nothing: the old task's exit starts
/// the stream of the ranks left, which the object joins at its next add.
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

/// A rank registered again ends the stream that reaches the object it
/// replaces. The add returns once that task has ended, and the next stream
/// reaches the new object.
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

/// A replacement that streams nothing takes its rank out of the engine's
/// stream as a removal does: the stream ends, and one opens for the others.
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

/// A worker that asks for its engine's events keeps a stream of its own
/// beside the one that the other ranks share: rank 0, or a worker at the
/// engine's address, which stands for the whole engine.
#[tokio::test]
async fn an_events_subscription_stays_its_workers_own() {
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
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
            .await
            .expect("both streams subscribe");
        // Rank 1's record on the events stream reaches the worker that
        // stands for the whole engine, and no worker of another rank.
        let mut expected = vec![Bed::at(&ranks[0], 1, 81)];
        expected.extend(whole.then(|| Bed::at(&events, 1, 71)));
        expected.sort_unstable();
        records(&reached, expected.len()).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut got = reached.records();
        got.sort_unstable();
        assert_eq!(got, expected, "{base}: each stream's own workers");
        let mut loads_only: Vec<bool> = engine
            .calls()
            .iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        loads_only.sort_unstable();
        assert_eq!(
            loads_only,
            [false, true],
            "{base}: the events stream, and one stream of load records"
        );
        let (own, _) = collector.slot_ids(events.url()).await;
        let (loads, _) = collector.slot_ids(ranks[0].url()).await;
        assert!(own.is_some() && loads.is_some() && own != loads);
        for worker in &ranks {
            assert_eq!(collector.slot_ids(worker.url()).await, (loads, None));
        }
        collector.stop().await;
    }
}

/// A rank registered again for the other kind of stream moves to that
/// kind's slot once the stream of the slot it leaves has ended. The end of
/// a shared stream clears no flag of its carrier, whose own may run by then.
#[tokio::test]
async fn a_rank_registered_again_for_another_kind_moves_to_that_kinds_slot() {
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
    let (loads, _) = collector.slot_ids(stays).await;
    let calls = |count| tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(count));
    calls(1).await.expect("the engine's stream subscribes");

    // Rank 1, for its events: its own stream, and a new one for the others.
    let events = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&events, SubscriptionKind::Events)
        .await;
    calls(3).await.expect("both streams subscribe");
    let (own, _) = collector.slot_ids(events.url()).await;
    let (shared, _) = collector.slot_ids(stays).await;
    assert!(own.is_some() && shared.is_some() && own != shared);
    assert_ne!(shared, loads, "the stream that reached the rank has ended");
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &ranks[2], &ranks[3]])
    );

    // And for its load records again: it joins the stream that runs.
    let back = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&back, SubscriptionKind::Loads)
        .await;
    assert_eq!(collector.slot_ids(back.url()).await, (shared, None));
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &back, &ranks[2], &ranks[3]])
    );

    // Rank 0 carries the shared stream. Its removal is dropped on its first
    // turn, and its next object, with the same runtime as in a registry,
    // asks for events before that stream's task has ended.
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
    calls(5)
        .await
        .expect("its own stream, and the others' again");
    let totals = carrier
        .runtime_state()
        .and_then(|state| state.kv_event_totals());
    assert!(
        totals.is_some_and(|totals| totals.events_subscribed),
        "the end of the shared stream left the flag of the rank's own stream"
    );
    let asked = engine.calls();
    let loads_only = asked.iter().filter(|(request, _)| request.loads_only);
    assert_eq!((loads_only.count(), asked.len()), (3, 5));
    collector.stop().await;
}

/// A stream reaches, and is carried by, only workers that the registry
/// holds: at a join, and at its start behind a carrier that left. A host
/// keeps the handle of a worker that it removes alive through the removal.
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

    // Rank 1 leaves the registry, and its removal is still to come.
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

/// A stream that ended by itself, refused by its engine as unimplemented,
/// starts again when a rank joins its slot, and then alone: neither a
/// rank's removal nor a second add of a member subscribes again.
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
    let ended = || async {
        while !collector.task_ended(ranks[0].url()).await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    collector
        .on_worker_added(&ranks[0], SubscriptionKind::Loads)
        .await;
    ended().await;

    collector
        .on_worker_added(&ranks[1], SubscriptionKind::Loads)
        .await;
    calls(2)
        .await
        .expect("the rank that joins gets a subscribe call");
    ended().await;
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

/// A rank that moves from its own events stream to its engine's stream of
/// load records joins that one once its own has ended. An add dropped in
/// that wait, while the sink's cleanup waits for a permit, files nothing.
#[tokio::test]
async fn an_add_dropped_between_two_slots_files_nothing() {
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
    calls(2).await.expect("both streams subscribe");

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
        "the add waits for the end of the rank's own stream"
    );
    assert_eq!(
        reach(&collector, ranks[1].url()).await,
        objects(&ranks[1..]),
        "the dropped add filed nothing"
    );
    drop(permits);

    collector
        .on_worker_added(&moved, SubscriptionKind::Loads)
        .await;
    assert_eq!(
        reach(&collector, ranks[1].url()).await,
        objects([&moved, &ranks[1], &ranks[2]])
    );
    assert_eq!(engine.calls().len(), 2, "it joined the stream that runs");
    collector.stop().await;
}
