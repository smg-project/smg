use std::{
    collections::HashMap,
    convert::Infallible,
    task::{Context, Poll},
};

use futures::stream::{self, BoxStream};
use metrics_exporter_prometheus::PrometheusBuilder;
use tokio::sync::{mpsc, watch, Notify};
use tonic::{
    body::Body,
    codegen::{http, BoxFuture, Service},
    server::ServerStreamingService,
    Request, Response, Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::*;
use crate::{
    common_proto::SubscribeKvEventsRequest,
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
};

/// Slowest heartbeat interval an idle relay emits (`DEFAULT_HEARTBEAT_BACKOFF`).
const SLOWEST_HEARTBEAT: Duration = Duration::from_secs(5);

type BatchTx = mpsc::UnboundedSender<Result<KvEventBatch, Status>>;
type ConnectRx = mpsc::UnboundedReceiver<(SubscribeKvEventsRequest, BatchTx)>;

fn heartbeat_batch(dp_rank: i32, running_requests: u32) -> KvEventBatch {
    KvEventBatch {
        dp_rank: Some(dp_rank),
        load: Some(EngineLoad {
            running_requests,
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn event_batch(sequence_number: u64) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        ..stored_batch(&[(sequence_number as i64, 16)])
    }
}

fn stamped_event_batch(
    sequence_number: u64,
    dp_rank: i32,
    running_requests: u32,
    publisher_incarnation: u64,
) -> KvEventBatch {
    KvEventBatch {
        dp_rank: Some(dp_rank),
        publisher_incarnation,
        load: Some(EngineLoad {
            running_requests,
            load_only: false,
            ..Default::default()
        }),
        ..event_batch(sequence_number)
    }
}

fn deadline_exceeded_count(worker: &Arc<dyn Worker>) -> u64 {
    worker
        .runtime_state()
        .and_then(|state| state.kv_event_totals())
        .map_or(0, |totals| {
            totals.stream_errors[kv_stream_error_slot(tonic::Code::DeadlineExceeded)]
        })
}

struct RecordedLoads(mpsc::UnboundedSender<u32>);

impl PushedLoadSink for RecordedLoads {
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

/// In-process engine fake whose subscribe calls hand their batch sender to the test.
#[derive(Clone, Debug)]
struct ChannelEngine(Arc<mpsc::UnboundedSender<(SubscribeKvEventsRequest, BatchTx)>>);

impl ChannelEngine {
    fn new() -> (Self, ConnectRx) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self(Arc::new(tx)), rx)
    }

    fn worker(&self, url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .build(),
        )
    }

    async fn subscribe(
        &self,
        request: SubscribeKvEventsRequest,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        let path = http::uri::PathAndQuery::from_static("/channel.Engine/SubscribeKvEvents");
        let codec = ProstCodec::<SubscribeKvEventsRequest, KvEventBatch>::default();
        tonic::client::Grpc::new(ChannelTransport(Arc::clone(&self.0)))
            .server_streaming(Request::new(request), path, codec)
            .await
            .map(Response::into_inner)
    }
}

#[derive(Clone)]
struct ChannelTransport(Arc<mpsc::UnboundedSender<(SubscribeKvEventsRequest, BatchTx)>>);

impl Service<http::Request<Body>> for ChannelTransport {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        let service = ChannelService(Arc::clone(&self.0));
        Box::pin(async move {
            let codec = ProstCodec::<KvEventBatch, SubscribeKvEventsRequest>::default();
            Ok(tonic::server::Grpc::new(codec)
                .server_streaming(service, request)
                .await)
        })
    }
}

struct ChannelService(Arc<mpsc::UnboundedSender<(SubscribeKvEventsRequest, BatchTx)>>);

impl ServerStreamingService<SubscribeKvEventsRequest> for ChannelService {
    type Response = KvEventBatch;
    type ResponseStream = BoxStream<'static, Result<KvEventBatch, Status>>;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<SubscribeKvEventsRequest>) -> Self::Future {
        let connects = Arc::clone(&self.0);
        Box::pin(async move {
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = connects.send((request.into_inner(), tx));
            let stream = stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            Ok(Response::new(Box::pin(stream) as _))
        })
    }
}

#[async_trait::async_trait]
impl EngineConnection for ChannelEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unimplemented("unscripted"))
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_at(start_seq, 0).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            start_sequence_number: start_seq,
            publisher_incarnation,
            ..Default::default()
        })
        .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .map(|stream| Box::pin(stream) as _)
    }
}

#[async_trait::async_trait]
impl EngineConnector for ChannelEngine {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

fn spawn_subscription(
    worker: &Arc<dyn Worker>,
    feed: Option<KvEventFeed<Said>>,
    load_sink: Option<Weak<dyn PushedLoadSink>>,
) -> (tokio::task::JoinHandle<()>, oneshot::Sender<()>) {
    let (leave, mut leaving) = oneshot::channel();
    let worker = Arc::clone(worker);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned subscription task to completion"
    )]
    let task = tokio::spawn(async move {
        let mut backoff = Backoff::with_seed(1);
        let url = worker.url().to_string();
        let roster = EngineRoster::single_cell(&worker);
        let avail = parking_lot::Mutex::new(());
        let _ = Rounds::subscription_loop(
            worker,
            url,
            roster,
            feed,
            "m".to_string(),
            &mut leaving,
            load_sink,
            &mut backoff,
            |_| {},
            &avail,
        )
        .await;
    });
    (task, leave)
}

#[tokio::test(start_paused = true)]
async fn a_silent_events_stream_reconnects_past_the_silence_limit() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recording = metrics::set_default_local_recorder(&recorder);

    let (worker, engine) = connected(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(heartbeat_batch(0, 1))]),
        Script::StreamOpen(vec![Ok(event_batch(1))]),
    ]));
    let sink = Arc::new(Said::default());
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), None);

    tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
        .await
        .expect("first subscribe call lands");

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
    assert_eq!(
        engine.calls().len(),
        1,
        "stream must not reconnect before STREAM_SILENCE_TIMEOUT"
    );

    tokio::time::timeout(Duration::from_secs(2), engine.wait_calls(2))
        .await
        .expect("a silent events stream reconnects past the silence limit");

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        sink.calls()
            .iter()
            .any(|call| call == "admit 7 rank 0 seq 1"),
        "reconnected stream delivers events: {:?}",
        sink.calls()
    );
    assert_eq!(deadline_exceeded_count(&worker), 1);
    assert_eq!(
        worker.stall_reason(),
        None,
        "a silent KV stream alone must not veto a worker as unreachable"
    );

    let rendered = handle.render();
    let line = rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_kv_event_stream_errors_total{")
                && line.contains("error=\"deadline_exceeded\"")
        })
        .unwrap_or_else(|| panic!("no deadline_exceeded stream error counted:\n{rendered}"));
    assert!(line.ends_with(" 1"), "{line}");

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn a_silent_loads_only_stream_reconnects_past_the_silence_limit() {
    let (worker, engine) = connected(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(heartbeat_batch(0, 1))]),
        Script::StreamOpen(vec![Ok(heartbeat_batch(0, 4))]),
    ]));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(RecordedLoads(tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let (task, leave) = spawn_subscription(&worker, None, Some(weak_loads));

    tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
        .await
        .expect("first loads-only subscribe call lands");
    let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
        .await
        .expect("initial load record delivered")
        .expect("channel stays open");
    assert_eq!(first, 1);

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
    assert_eq!(
        engine.calls().len(),
        1,
        "loads-only stream must not reconnect before STREAM_SILENCE_TIMEOUT"
    );

    let requests = tokio::time::timeout(Duration::from_secs(2), engine.wait_calls(2))
        .await
        .expect("a silent loads-only stream reconnects past the silence limit");
    assert!(requests.iter().all(|req| req.loads_only));

    let running = tokio::time::timeout(Duration::from_secs(1), rx.recv())
        .await
        .expect("reconnected loads-only stream delivers load record")
        .expect("channel stays open");
    assert_eq!(running, 4);
    assert_eq!(deadline_exceeded_count(&worker), 1);
    assert_eq!(
        worker.stall_reason(),
        None,
        "a silent loads-only stream alone must not veto a worker as unreachable"
    );

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn a_stream_that_goes_silent_after_activity_or_mid_snapshot_reconnects() {
    let (worker, engine) = connected(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(stamped_event_batch(1, 0, 2, 77))]),
        Script::StreamOpen(vec![Ok(event_batch(2))]),
    ]));
    let sink = Arc::new(Said {
        applied: 1,
        ..Said::default()
    });
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), None);

    tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
        .await
        .expect("first subscribe call lands");
    tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
    assert_eq!(engine.calls().len(), 1);
    assert!(sink
        .calls()
        .iter()
        .any(|call| call == "admit 7 rank 0 seq 1"));

    let calls = tokio::time::timeout(Duration::from_secs(2), engine.wait_calls(2))
        .await
        .expect("mid-stream silence reconnects");
    assert_eq!(
        calls[1].publisher_incarnation, 77,
        "silence reconnect must preserve the stream's publisher incarnation"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(sink
        .calls()
        .iter()
        .any(|call| call == "admit 7 rank 0 seq 2"));
    assert_eq!(deadline_exceeded_count(&worker), 1);

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");

    let chunk0 = KvEventBatch {
        sequence_number: 6,
        dp_rank: Some(0),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: false,
            ..Default::default()
        }),
        snapshot: Some(KvSnapshotChunk {
            index: 0,
            count: 2,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (worker, engine) = connected(Script::Sequence(vec![
        Script::StreamOpen(vec![Ok(chunk0)]),
        Script::Open,
    ]));
    let sink = Arc::new(Said::default());
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), None);

    tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
        .await
        .expect("first subscribe call lands");
    tokio::time::timeout(
        STREAM_SILENCE_TIMEOUT + Duration::from_secs(2),
        engine.wait_calls(2),
    )
    .await
    .expect("silence mid-snapshot reconnects");

    let said: Vec<String> = sink
        .calls()
        .into_iter()
        .filter(|call| !call.starts_with("cursor"))
        .collect();
    assert!(
        said.starts_with(&[
            "reconnected 7".to_string(),
            "resync 7 None snapshot".to_string(),
            "admit 7 rank 0 seq 6 chunk".to_string(),
            "resync 7 None snapshot_abandoned".to_string(),
        ]),
        "silence mid-snapshot must abandon the open snapshot before reconnecting: {said:?}"
    );
    assert_eq!(deadline_exceeded_count(&worker), 1);

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn heartbeats_alone_keep_the_stream_open_until_they_stop() {
    let beats: u32 = 12;
    for kind in [SubscriptionKind::Events, SubscriptionKind::Loads] {
        let (engine, mut connects) = ChannelEngine::new();
        let worker = engine.worker(URL);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let load_sink = Arc::new(RecordedLoads(tx));
        let weak_loads: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
        let sink = Arc::new(Said::default());
        let feed = match kind {
            SubscriptionKind::Events => Some((Arc::clone(&sink), 7)),
            SubscriptionKind::Loads => None,
        };
        let (task, leave) = spawn_subscription(&worker, feed, Some(weak_loads));

        let (_req1, stream_tx1) = tokio::time::timeout(Duration::from_secs(1), connects.recv())
            .await
            .expect("first subscribe call lands")
            .expect("connect channel open");

        stream_tx1.send(Ok(heartbeat_batch(0, 0))).unwrap();
        let initial = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .expect("initial heartbeat arrives")
            .expect("load channel open");
        assert_eq!(initial, 0);

        for n in 1..=beats {
            tokio::time::sleep(SLOWEST_HEARTBEAT).await;
            stream_tx1.send(Ok(heartbeat_batch(0, n))).unwrap();
            let value = tokio::time::timeout(Duration::from_secs(1), rx.recv())
                .await
                .unwrap_or_else(|_| panic!("{kind:?}: heartbeat {n} arrived on schedule"))
                .expect("load channel stays open");
            assert_eq!(value, n);
        }
        let last_beat_at = tokio::time::Instant::now();
        assert!(
            connects.try_recv().is_err(),
            "{kind:?}: heartbeats alone must keep the stream open past STREAM_SILENCE_TIMEOUT"
        );
        assert_eq!(deadline_exceeded_count(&worker), 0);

        tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
        assert!(
            connects.try_recv().is_err(),
            "{kind:?}: stream must wait a full STREAM_SILENCE_TIMEOUT after the last heartbeat"
        );

        let (_req2, _stream_tx2) = tokio::time::timeout(Duration::from_secs(2), connects.recv())
            .await
            .unwrap_or_else(|_| panic!("{kind:?}: stream reconnects after heartbeats stop"))
            .expect("connect channel open");
        assert!(
            last_beat_at.elapsed() >= STREAM_SILENCE_TIMEOUT,
            "{kind:?}: reconnect happened before STREAM_SILENCE_TIMEOUT elapsed"
        );
        assert_eq!(deadline_exceeded_count(&worker), 1);
        assert_eq!(
            worker.stall_reason(),
            None,
            "{kind:?}: silence timeout must not veto a worker before the replacement stream delivers data"
        );
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "{kind:?}: silence timeout must not flag a pending transport failure"
        );

        drop(stream_tx1);
        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }
}

#[tokio::test(start_paused = true)]
async fn events_after_initial_heartbeat_keep_the_stream_open_until_they_stop() {
    let count: u64 = 12;
    let (engine, mut connects) = ChannelEngine::new();
    let worker = engine.worker(URL);
    let (load_tx, mut load_rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(RecordedLoads(load_tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let admitted = Arc::new(Notify::new());
    let sink = Arc::new(Said {
        in_admit: Some(Box::new({
            let admitted = Arc::clone(&admitted);
            move || admitted.notify_one()
        })),
        ..Said::default()
    });
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), Some(weak_loads));

    let (_req1, stream_tx1) = tokio::time::timeout(Duration::from_secs(1), connects.recv())
        .await
        .expect("first subscribe call lands")
        .expect("connect channel open");

    stream_tx1.send(Ok(heartbeat_batch(0, 1))).unwrap();
    let initial = tokio::time::timeout(Duration::from_secs(1), load_rx.recv())
        .await
        .expect("initial heartbeat arms stream")
        .expect("load channel open");
    assert_eq!(initial, 1);

    for seq in 1..=count {
        tokio::time::sleep(SLOWEST_HEARTBEAT).await;
        let expected = format!("admit 7 rank 0 seq {seq}");
        let notified = admitted.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        stream_tx1.send(Ok(event_batch(seq))).unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while !sink.calls().iter().any(|call| call == &expected) {
                notified.as_mut().await;
                notified.set(admitted.notified());
                notified.as_mut().enable();
            }
        })
        .await
        .unwrap_or_else(|_| panic!("event {seq} admitted"));
    }
    let last_event_at = tokio::time::Instant::now();
    assert!(
        connects.try_recv().is_err(),
        "events alone must keep an armed stream open past STREAM_SILENCE_TIMEOUT"
    );
    assert_eq!(deadline_exceeded_count(&worker), 0);

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
    assert!(
        connects.try_recv().is_err(),
        "stream must wait a full STREAM_SILENCE_TIMEOUT after the last event"
    );

    let (_req2, _stream_tx2) = tokio::time::timeout(Duration::from_secs(2), connects.recv())
        .await
        .expect("armed stream reconnects once events stop")
        .expect("connect channel open");
    assert!(
        last_event_at.elapsed() >= STREAM_SILENCE_TIMEOUT,
        "reconnect happened before STREAM_SILENCE_TIMEOUT elapsed"
    );
    assert_eq!(deadline_exceeded_count(&worker), 1);

    drop(stream_tx1);
    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn streams_without_pushed_load_records_stay_open_when_idle() {
    let idle = STREAM_SILENCE_TIMEOUT * 3 + Duration::from_secs(5);

    {
        let (worker, engine) = connected(Script::Open);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let load_sink = Arc::new(RecordedLoads(tx));
        let weak_loads: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
        let (task, leave) = spawn_subscription(&worker, None, Some(weak_loads));

        let calls = tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
            .await
            .expect("loads-only subscribe call lands");
        assert!(calls[0].loads_only);

        tokio::time::sleep(idle).await;
        assert_eq!(
            engine.calls().len(),
            1,
            "silent loads-only stream without pushed loads must not reconnect"
        );
        assert_eq!(deadline_exceeded_count(&worker), 0);
        assert_eq!(worker.stall_reason(), None);
        assert!(rx.try_recv().is_err());

        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }

    {
        let (worker, engine) = connected(Script::StreamOpen(vec![Ok(event_batch(1))]));
        let (tx, _rx) = mpsc::unbounded_channel();
        let load_sink = Arc::new(RecordedLoads(tx));
        let weak_loads: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
        let (task, leave) = spawn_subscription(&worker, None, Some(weak_loads));

        tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
            .await
            .expect("loads-only subscribe call lands");

        tokio::time::sleep(idle).await;
        assert_eq!(
            engine.calls().len(),
            1,
            "loads-only stream with load-less batches must not reconnect when idle"
        );
        assert_eq!(deadline_exceeded_count(&worker), 0);

        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }

    {
        let (worker, engine) = connected(Script::StreamOpen(vec![
            Ok(event_batch(1)),
            Ok(event_batch(2)),
        ]));
        let sink = Arc::new(Said {
            applied: 2,
            ..Said::default()
        });
        let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), None);

        tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
            .await
            .expect("events subscribe call lands");

        tokio::time::sleep(idle).await;
        assert_eq!(
            engine.calls().len(),
            1,
            "events stream without pushed load records must not reconnect when idle"
        );
        assert_eq!(deadline_exceeded_count(&worker), 0);
        assert_eq!(worker.stall_reason(), None);
        let calls = sink.calls();
        assert!(calls.iter().any(|call| call == "admit 7 rank 0 seq 1"));
        assert!(calls.iter().any(|call| call == "admit 7 rank 0 seq 2"));
        assert!(
            !calls.iter().any(|call| call.starts_with("resync")),
            "idle load-less events stream must not trigger resync: {calls:?}"
        );

        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }

    {
        let (worker, engine) = connected(Script::Open);
        let sink = Arc::new(Said::default());
        let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), None);

        tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
            .await
            .expect("events subscribe call lands");

        tokio::time::sleep(idle).await;
        assert_eq!(
            engine.calls().len(),
            1,
            "events stream silent before any load record must not reconnect"
        );
        assert_eq!(deadline_exceeded_count(&worker), 0);

        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }
}

#[tokio::test(start_paused = true)]
async fn stream_arms_silence_limit_once_first_load_record_arrives() {
    let (engine, mut connects) = ChannelEngine::new();
    let worker = engine.worker(URL);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(RecordedLoads(tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let admitted = Arc::new(Notify::new());
    let sink = Arc::new(Said {
        in_admit: Some(Box::new({
            let admitted = Arc::clone(&admitted);
            move || admitted.notify_one()
        })),
        ..Said::default()
    });
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), Some(weak_loads));

    let (_req1, stream_tx1) = tokio::time::timeout(Duration::from_secs(1), connects.recv())
        .await
        .expect("subscribe call lands")
        .expect("connect channel open");

    let notified = admitted.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    stream_tx1.send(Ok(event_batch(1))).unwrap();
    tokio::time::timeout(Duration::from_secs(1), notified)
        .await
        .expect("initial load-less event admitted");

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT + Duration::from_secs(5)).await;
    assert!(
        connects.try_recv().is_err(),
        "stream must stay open while unarmed past STREAM_SILENCE_TIMEOUT"
    );
    assert_eq!(deadline_exceeded_count(&worker), 0);

    stream_tx1.send(Ok(heartbeat_batch(0, 3))).unwrap();
    let load = tokio::time::timeout(Duration::from_secs(1), rx.recv())
        .await
        .expect("first load record arrives")
        .expect("load channel stays open");
    assert_eq!(load, 3);
    let armed_at = tokio::time::Instant::now();

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT - Duration::from_secs(1)).await;
    assert!(
        connects.try_recv().is_err(),
        "armed stream must wait a full STREAM_SILENCE_TIMEOUT before reconnecting"
    );

    let (_req2, _stream_tx2) = tokio::time::timeout(Duration::from_secs(2), connects.recv())
        .await
        .expect("armed stream reconnects once silent past STREAM_SILENCE_TIMEOUT")
        .expect("connect channel open");
    assert!(
        armed_at.elapsed() >= STREAM_SILENCE_TIMEOUT,
        "reconnect happened before STREAM_SILENCE_TIMEOUT elapsed"
    );
    assert_eq!(deadline_exceeded_count(&worker), 1);

    drop(stream_tx1);
    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

/// Direct-ZMQ load streams stay unarmed after pushing load records so silence
/// does not reopen the stream, re-emit stale cached samples, or clear a liveness veto.
#[tokio::test(start_paused = true)]
async fn zmq_load_stream_stays_unarmed_and_preserves_liveness_veto() {
    let engine = ScriptedEngine::new(Script::StreamOpen(vec![Ok(heartbeat_batch(0, 1))]));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://z1:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .health_config(no_health_check())
            .engine_connection(engine.clone())
            .build(),
    );
    let (tx, mut rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(RecordedLoads(tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let (task, leave) = spawn_subscription(&worker, None, Some(weak_loads));

    let calls = tokio::time::timeout(Duration::from_secs(1), engine.wait_calls(1))
        .await
        .expect("loads-only subscribe call lands");
    assert!(calls[0].loads_only);
    let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
        .await
        .expect("initial load record delivered")
        .expect("load channel stays open");
    assert_eq!(first, 1);

    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));

    tokio::time::sleep(STREAM_SILENCE_TIMEOUT * 3 + Duration::from_secs(5)).await;
    assert_eq!(
        engine.calls().len(),
        1,
        "direct-ZMQ load stream must stay unarmed and never reconnect on silence"
    );
    assert_eq!(deadline_exceeded_count(&worker), 0);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "silent direct-ZMQ load stream must not clear an Unreachable veto"
    );
    assert!(rx.try_recv().is_err());

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn zmq_vllm_synthetic_heartbeat_preserves_unreachable_and_skips_records_stopped() {
    use crate::{load::monitor::WorkerMonitor, test_support::LoadReaders, worker::RuntimeType};

    let (engine, mut connects) = ChannelEngine::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://zv1:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .engine_connection(engine.clone())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).unwrap();
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let weak_loads: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
    let (task, leave) = spawn_subscription(&worker, None, Some(weak_loads));

    let (_req, stream_tx) = tokio::time::timeout(Duration::from_secs(1), connects.recv())
        .await
        .expect("subscribe call lands")
        .expect("channel open");

    stream_tx.send(Ok(heartbeat_batch(0, 1))).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while {
            monitor.flush_pushed_for_test();
            monitor.load_snapshot().get(worker.url()).is_none()
        } {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("initial genuine record reaches monitor");

    let rt = worker.runtime_state().expect("runtime state");
    assert!(
        !rt.pushes_load_records(),
        "direct-ZMQ vLLM must stay excluded from remote records_stopped freshness checks"
    );

    tokio::time::advance(Duration::from_secs(60)).await;
    liveness::sweep_with(
        &worker,
        Duration::from_secs(15),
        Duration::from_secs(60),
        Duration::from_secs(20),
    );
    assert_eq!(worker.stall_reason(), None);

    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    let age_before = rt.contact_age();
    let mut synthetic = heartbeat_batch(0, 2);
    synthetic.replayed = true;
    stream_tx.send(Ok(synthetic)).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while {
            monitor.flush_pushed_for_test();
            monitor
                .load_snapshot()
                .get(worker.url())
                .is_none_or(|r| r.loads[0].num_running_reqs != 2)
        } {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("synthetic heartbeat still updates monitor");
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "synthetic heartbeat must not clear Unreachable"
    );
    assert!(
        rt.contact_age() >= age_before,
        "synthetic heartbeat must not refresh last_contact_ms"
    );

    stream_tx.send(Ok(heartbeat_batch(0, 3))).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while worker.stall_reason().is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("genuine engine output clears Unreachable");

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn heartbeats_during_an_open_snapshot_keep_it_alive_until_silence_abandons_it() {
    let (engine, mut connects) = ChannelEngine::new();
    let worker = engine.worker(URL);
    let (load_tx, mut load_rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(RecordedLoads(load_tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let sink = Arc::new(Said::default());
    let (task, leave) = spawn_subscription(&worker, Some((Arc::clone(&sink), 7)), Some(weak_loads));

    let (_req1, stream_tx1) = tokio::time::timeout(Duration::from_secs(1), connects.recv())
        .await
        .expect("first subscribe call lands")
        .expect("connect channel open");

    let chunk0 = KvEventBatch {
        sequence_number: 6,
        dp_rank: Some(0),
        load: Some(EngineLoad {
            running_requests: 1,
            load_only: false,
            ..Default::default()
        }),
        snapshot: Some(KvSnapshotChunk {
            index: 0,
            count: 2,
            ..Default::default()
        }),
        ..Default::default()
    };
    stream_tx1.send(Ok(chunk0)).unwrap();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(1), load_rx.recv())
            .await
            .expect("chunk0 load arrives")
            .expect("load channel open"),
        1
    );

    for n in 2..=6 {
        tokio::time::sleep(SLOWEST_HEARTBEAT).await;
        stream_tx1.send(Ok(heartbeat_batch(0, n))).unwrap();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), load_rx.recv())
                .await
                .unwrap_or_else(|_| panic!("snapshot heartbeat {n} arrives"))
                .expect("load channel open"),
            n
        );
    }
    assert!(
        connects.try_recv().is_err(),
        "heartbeats during an open snapshot must keep it alive past STREAM_SILENCE_TIMEOUT"
    );
    assert!(
        !sink
            .calls()
            .iter()
            .any(|call| call == "resync 7 None snapshot_abandoned"),
        "heartbeats must not abandon an open snapshot"
    );

    let last_beat_at = tokio::time::Instant::now();
    let (_req2, _stream_tx2) = tokio::time::timeout(
        STREAM_SILENCE_TIMEOUT + Duration::from_secs(2),
        connects.recv(),
    )
    .await
    .expect("stopping heartbeats mid-snapshot triggers silence reconnect")
    .expect("connect channel open");
    assert!(last_beat_at.elapsed() >= STREAM_SILENCE_TIMEOUT);
    assert!(
        sink.calls()
            .iter()
            .any(|call| call == "resync 7 None snapshot_abandoned"),
        "silence after mid-snapshot heartbeats must abandon the open snapshot: {:?}",
        sink.calls()
    );
    assert_eq!(deadline_exceeded_count(&worker), 1);

    drop(stream_tx1);
    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

#[tokio::test(start_paused = true)]
async fn resync_watch_and_shutdown_cancel_a_silent_armed_stream_without_deadline_exceeded() {
    let (engine, mut connects) = ChannelEngine::new();
    let worker = engine.worker(URL);
    let sink = Arc::new(Said::default());
    let avail = parking_lot::Mutex::new(());
    let sub = WorkerSubscription {
        worker: &worker,
        worker_url: worker.url(),
        roster: EngineRoster::single_cell(&worker),
        role: Role::Index { sink: &sink, id: 7 },
        model_id: "m",
        load_sink: None,
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let client = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("client");
    let (_leave, mut shutdown_rx) = oneshot::channel();
    let Subscribed::Stream(stream) = subscribe_with_deadline(
        client.as_ref(),
        (0, 0),
        SubscriptionKind::Events,
        None,
        None,
        &mut shutdown_rx,
        Duration::from_secs(5),
    )
    .await
    else {
        panic!("expected stream");
    };
    let (_req, stream_tx) = connects.recv().await.expect("connect recorded");
    stream_tx.send(Ok(heartbeat_batch(0, 1))).unwrap();

    let (resync_tx, resync_rx) = watch::channel(0_u64);
    let mut resync = ResyncWatch {
        changes: resync_rx,
        applied: 0,
        resynced: false,
    };
    let mut snapshot = None;
    let opened_at = tokio::time::Instant::now().into_std();
    let (drained, ()) = tokio::join!(
        Rounds::drain_stream_resync(
            &sub,
            stream,
            opened_at,
            &mut snapshot,
            &mut shutdown_rx,
            Some(&mut resync),
        ),
        async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            let _ = resync_tx.send(1);
        }
    );
    assert!(
        matches!(
            drained,
            Drained::Ended {
                result: StreamResult::ResyncRequested,
                applied: false,
            }
        ),
        "resync watch must interrupt a silent armed stream before STREAM_SILENCE_TIMEOUT"
    );
    assert_eq!(deadline_exceeded_count(&worker), 0);
    drop(stream_tx);

    let engine = Arc::new(ScriptedEngine::new(Script::StreamOpen(vec![Ok(
        heartbeat_batch(0, 1),
    )])));
    let unreachable: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .engine_connector(engine)
            .build(),
    );
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        unreachable.record_circuit_breaker_outcome(false);
    }
    unreachable.set_stall(Some(StallReason::Unreachable));
    let roster = EngineRoster::single_cell(&unreachable);
    roster.store(Arc::new(roster.load().purge_retained(None)));
    let sub = WorkerSubscription {
        worker: &unreachable,
        worker_url: unreachable.url(),
        roster,
        role: Role::Index { sink: &sink, id: 7 },
        model_id: "m",
        load_sink: None,
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let client = unreachable
        .engine_connection()
        .await
        .expect("connect")
        .expect("client");
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let Subscribed::Stream(stream) = subscribe_with_deadline(
        client.as_ref(),
        (0, 0),
        SubscriptionKind::Events,
        None,
        None,
        &mut shutdown_rx,
        Duration::from_secs(5),
    )
    .await
    else {
        panic!("expected stream");
    };
    let mut snapshot = None;
    let opened_at = tokio::time::Instant::now().into_std();
    let (drained, ()) = tokio::join!(
        Rounds::drain_stream_resync(
            &sub,
            stream,
            opened_at,
            &mut snapshot,
            &mut shutdown_rx,
            None,
        ),
        async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            let _ = shutdown_tx.send(());
        }
    );
    assert!(matches!(drained, Drained::Shutdown));
    assert_eq!(deadline_exceeded_count(&unreachable), 0);
    assert_eq!(unreachable.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(unreachable.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test(start_paused = true)]
async fn local_processing_past_old_deadline_does_not_falsely_time_out_the_next_read() {
    let (tx, rx) = mpsc::unbounded_channel();
    let raw = Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    let opened_at = tokio::time::Instant::now().into_std();
    let mut stream = TrackedStream::new(raw, true, opened_at);
    let mut silence = std::pin::pin!(tokio::time::sleep(STREAM_SILENCE_TIMEOUT));

    let (read, ()) = tokio::join!(next_within(&mut stream, silence.as_mut(), None), async {
        tokio::time::sleep(STREAM_SILENCE_TIMEOUT + Duration::from_secs(5)).await;
        tx.send(Ok(heartbeat_batch(0, 1))).unwrap();
    });
    assert!(matches!(read, Some((Ok(batch), _, _)) if batch.load.is_some()));

    tx.send(Ok(event_batch(1))).unwrap();
    assert!(matches!(
        next_within(&mut stream, silence.as_mut(), Some(STREAM_SILENCE_TIMEOUT)).await,
        Some((Ok(batch), _, _)) if batch.sequence_number == 1
    ));

    tokio::time::advance(STREAM_SILENCE_TIMEOUT + Duration::from_secs(5)).await;

    let (read, expected_wake) = tokio::join!(
        next_within(&mut stream, silence.as_mut(), Some(STREAM_SILENCE_TIMEOUT)),
        async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let at = tokio::time::Instant::now().into_std();
            tx.send(Ok(event_batch(2))).unwrap();
            at
        }
    );
    match read {
        Some((Ok(batch), received_at, sent_by)) => {
            assert_eq!(batch.sequence_number, 2);
            assert_eq!(sent_by, expected_wake);
            assert_eq!(received_at, expected_wake);
        }
        other => panic!("expected batch 2, got {other:?}"),
    }

    // Advance near the armed deadline so the old timer fires mid-wait and resets cleanly.
    tokio::time::advance(STREAM_SILENCE_TIMEOUT - Duration::from_secs(2)).await;
    let (read, expected_wake) = tokio::join!(
        next_within(&mut stream, silence.as_mut(), Some(STREAM_SILENCE_TIMEOUT)),
        async {
            tokio::time::sleep(Duration::from_secs(3)).await;
            let at = tokio::time::Instant::now().into_std();
            tx.send(Ok(event_batch(3))).unwrap();
            at
        }
    );
    match read {
        Some((Ok(batch), received_at, sent_by)) => {
            assert_eq!(batch.sequence_number, 3);
            assert_eq!(sent_by, expected_wake);
            assert_eq!(received_at, expected_wake);
        }
        other => panic!("expected batch 3 after early timer reset, got {other:?}"),
    }

    let started = tokio::time::Instant::now();
    let timed_out = tokio::time::timeout(
        STREAM_SILENCE_TIMEOUT + Duration::from_secs(1),
        next_within(&mut stream, silence.as_mut(), Some(STREAM_SILENCE_TIMEOUT)),
    )
    .await
    .expect("silent stream must time out within STREAM_SILENCE_TIMEOUT");
    match timed_out {
        Some((Err(status), _, _)) => {
            assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
            assert!(
                started.elapsed() >= STREAM_SILENCE_TIMEOUT,
                "elapsed {:?} < {:?}",
                started.elapsed(),
                STREAM_SILENCE_TIMEOUT
            );
        }
        Some((Ok(_), _, _)) => panic!("silent stream yielded an unexpected batch"),
        None => panic!("silent stream ended cleanly instead of timing out"),
    }
    drop(tx);
}
