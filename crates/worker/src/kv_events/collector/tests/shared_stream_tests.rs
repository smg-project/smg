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

/// An engine whose streams of load records a case feeds. Every open stream
/// takes each record sent, as each stream of an engine carries every rank's.
#[derive(Clone, Debug, Default)]
struct FedEngine(Arc<Fed>);

#[derive(Debug, Default)]
struct Fed {
    streams: parking_lot::Mutex<Vec<mpsc::UnboundedSender<KvEventBatch>>>,
    calls: AtomicUsize,
}

impl FedEngine {
    /// The worker of `rank` among the four of the engine at `base`,
    /// connected to this engine.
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

    /// The subscribe calls the engine got so far.
    fn calls(&self) -> usize {
        self.0.calls.load(Ordering::Relaxed)
    }

    /// The streams still open: one whose reader is gone is closed.
    fn open(&self) -> usize {
        let mut streams = self.0.streams.lock();
        streams.retain(|stream| !stream.is_closed());
        streams.len()
    }

    /// The load record of `rank`, `running` requests, on every open stream.
    fn send(&self, rank: i32, running: u32) {
        let batch = load_of(rank, running);
        let mut streams = self.0.streams.lock();
        streams.retain(|stream| stream.send(batch.clone()).is_ok());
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
        let (stream, records) = mpsc::unbounded_channel();
        self.0.streams.lock().push(stream);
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

/// A load sink that notes each record that reaches it: the worker object,
/// the rank and the running requests.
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

/// A collector whose load sink notes what reaches it, the engine its
/// workers connect to, and the workers added for the engine's load records.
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

    /// The record of `rank` as it reaches `worker`.
    fn at(worker: &Arc<dyn Worker>, rank: i32, running: u32) -> (usize, i32, u32) {
        (object(worker), rank, running)
    }

    /// Wait for `count` records to have reached the sink, and return them.
    async fn reached(&self, count: usize) -> Vec<(usize, i32, u32)> {
        records(&self.reached, count).await
    }

    /// Whether `worker` carries a stream: a stream's counters are its
    /// carrier's.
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
/// with no second stream. One that leaves is reached no more, and the
/// stream goes on for the others.
#[tokio::test]
async fn a_rank_joins_and_leaves_a_running_stream_with_no_restart() {
    let base = "grpc://shared-joins:9000";
    let bed = Bed::of(base, 2).await;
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

    bed.collector.on_worker_removed(late.url()).await;
    bed.engine.send(2, 22);
    bed.engine.send(1, 6);
    assert_eq!(bed.reached(3).await[2], Bed::at(&bed.ranks[1], 1, 6));
    assert_eq!(bed.engine.calls(), 1, "the stream goes on for the others");
    assert_eq!(bed.collector.slot_ids(late.url()).await, (None, None));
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
        // removal waits for the task's end. Then the removal is dropped.
        let mut removal = std::pin::pin!(bed.collector.on_worker_removed(&url));
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
            "the removal waits for the old task to end"
        );
    }
    wait_until("the old task's exit starts the next stream", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    bed.engine.send(1, 41);
    assert_eq!(bed.reached(1).await, [Bed::at(&bed.ranks[1], 1, 41)]);
    bed.collector.stop().await;
}

/// An add dropped while it waits for the stream it replaces to end files
/// nothing (a host may run the add under a timeout): the old task's exit
/// starts the stream of the ranks that are left, and the object given is
/// reached by no stream until it is added again.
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

    // The next add of the object joins the stream that runs.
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

/// A rank registered again takes its place among the workers the stream
/// reaches, with no restart. Where it carries the stream, the stream
/// restarts, and reaches the new object.
#[traced_test]
#[tokio::test]
async fn a_re_registered_rank_restarts_the_stream_only_where_it_carries_it() {
    let base = "grpc://shared-again:9000";
    let bed = Bed::of(base, 4).await;
    let again = bed.engine.rank(base, 2);
    bed.collector
        .on_worker_added(&again, SubscriptionKind::Loads)
        .await;
    bed.engine.send(2, 50);
    assert_eq!(bed.reached(1).await, [Bed::at(&again, 2, 50)]);
    assert_eq!(bed.engine.calls(), 1);
    assert!(!logs_contain("Restarting KV event subscription"));

    let carrier = bed.engine.rank(base, 0);
    bed.collector
        .on_worker_added(&carrier, SubscriptionKind::Loads)
        .await;
    assert!(logs_contain(
        "Restarting KV event subscription for a re-registered worker"
    ));
    wait_until("the engine's stream opens again", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    bed.engine.send(0, 51);
    bed.engine.send(2, 52);
    assert_eq!(
        bed.reached(3).await[1..],
        [Bed::at(&carrier, 0, 51), Bed::at(&again, 2, 52)]
    );
    bed.collector.stop().await;
}

/// A replacement that streams nothing takes its rank out of the workers
/// the stream reaches. The stream goes on unless the rank carried it.
#[traced_test]
#[tokio::test]
async fn a_replacement_that_streams_nothing_leaves_the_engines_stream_to_the_others() {
    let base = "grpc://shared-nothing:9000";
    let bed = Bed::of(base, 3).await;
    bed.collector
        .on_worker_added_without_stream(&bed.engine.rank(base, 2))
        .await;
    bed.engine.send(2, 60);
    bed.engine.send(1, 61);
    assert_eq!(bed.reached(1).await, [Bed::at(&bed.ranks[1], 1, 61)]);
    assert_eq!(bed.engine.calls(), 1, "the stream goes on");
    assert!(!logs_contain("Ending the KV event subscription"));

    bed.collector
        .on_worker_added_without_stream(&bed.engine.rank(base, 0))
        .await;
    assert!(logs_contain(
        "Ending the KV event subscription of a replaced worker"
    ));
    wait_until("the stream opens again under rank 1", || {
        bed.engine.calls() == 2 && bed.engine.open() == 1
    })
    .await;
    bed.engine.send(0, 62);
    bed.engine.send(1, 63);
    assert_eq!(bed.reached(2).await[1], Bed::at(&bed.ranks[1], 1, 63));
    bed.collector.stop().await;
}

/// A worker that asks for its engine's events keeps a stream of its own,
/// beside the one its engine's other ranks share for their load records:
/// rank 0 of the engine, or a worker at the engine's own address, which
/// stands for the whole engine. Each stream's records reach its own workers.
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
/// kind's slot. The slot it leaves follows as at a removal: its own events
/// stream ends, and the engine's stream of load records goes on for the
/// others, under another rank where it carried it. The end of the shared
/// stream that it carried clears no flag of its own stream, which runs by
/// then.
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

    // Rank 1, for its events now: a stream of its own, and the others' goes on.
    let events = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&events, SubscriptionKind::Events)
        .await;
    calls(2).await.expect("the rank's own stream subscribes");
    let (own, _) = collector.slot_ids(events.url()).await;
    assert!(own.is_some() && own != loads, "a stream of its own");
    assert_eq!(collector.slot_ids(stays).await, (loads, None));
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &ranks[2], &ranks[3]]),
        "the shared stream reaches the rank no more"
    );

    // And for its load records again: back among the engine's ranks, on the
    // turn that ends its own stream.
    let back = engine.rank_worker(base, 1, 4);
    collector
        .on_worker_added(&back, SubscriptionKind::Loads)
        .await;
    assert_eq!(collector.slot_ids(back.url()).await, (loads, None));
    assert_eq!(
        reach(&collector, stays).await,
        objects([&ranks[0], &back, &ranks[2], &ranks[3]]),
        "the shared stream reaches the object that came back"
    );

    // Rank 0 carries the shared stream: it moves out, and the stream starts
    // again under the lowest rank left, beside rank 0's own. The new object
    // has the runtime of the one it replaces, as in a registry.
    let carrier = engine.rank_worker(base, 0, 4);
    assert!(carrier.inherit_shared_state_from(ranks[0].as_ref()));
    collector
        .on_worker_added(&carrier, SubscriptionKind::Events)
        .await;
    let totals = carrier
        .runtime_state()
        .and_then(|state| state.kv_event_totals());
    assert!(
        totals.is_some_and(|totals| totals.events_subscribed),
        "the end of the shared stream left the flag of the rank's own stream"
    );
    calls(4).await.expect("both streams subscribe");
    let (shared, _) = collector.slot_ids(stays).await;
    let (own, _) = collector.slot_ids(carrier.url()).await;
    assert!(shared.is_some() && shared != loads, "a new shared stream");
    assert!(own.is_some() && own != shared, "beside the rank's own");
    tokio::time::sleep(Duration::from_millis(50)).await;
    let asked: Vec<bool> = engine
        .calls()
        .iter()
        .map(|(request, _)| request.loads_only)
        .collect();
    assert_eq!(asked.iter().filter(|loads_only| **loads_only).count(), 2);
    assert_eq!(asked.len(), 4, "no stream more: {asked:?}");
    collector.stop().await;
}
