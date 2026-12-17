//! A gRPC worker's load comes from its stream alone: no tick and no join
//! asks it. An HTTP worker is asked at every tick.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::{
    connection::engine::{EngineConnection, EngineConnector, ZmqLink},
    load::counts::PollTotals,
    test_support::RefusedAddress,
};

/// A host's connector that counts each try to reach a gRPC engine.
#[derive(Debug, Default)]
struct CountedConnect(AtomicUsize);

impl CountedConnect {
    fn tries(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl EngineConnector for CountedConnect {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err("no engine".to_string())
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC worker runs no handshake".to_string())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err("no engine".to_string())
    }
}

/// A `Ready` gRPC worker of model `m`, registered, that reaches its engine
/// through `connector`.
fn grpc_worker(
    registry: &WorkerRegistry,
    url: &str,
    connector: &Arc<CountedConnect>,
) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .engine_connector(Arc::clone(connector) as Arc<dyn EngineConnector>)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).unwrap();
    worker
}

fn group(connection_mode: ConnectionMode) -> WorkerGroupKey {
    WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode,
    }
}

#[tokio::test]
async fn a_tick_does_not_poll_a_grpc_worker_that_has_pushed_nothing() {
    let (registry, monitor) = build_monitor();
    let connector = Arc::new(CountedConnect::default());
    grpc_worker(&registry, "grpc://engine.invalid:50051", &connector);
    let interval = Duration::from_secs(5);
    poll_group_once(
        &monitor,
        &group(ConnectionMode::Grpc),
        interval,
        Instant::now(),
    )
    .await;
    assert_eq!(connector.tries(), 0);
    assert_eq!(monitor.poll_totals(), PollTotals::default());
}

#[tokio::test]
async fn a_tick_does_not_poll_a_grpc_worker_whose_pushes_went_quiet() {
    let (registry, monitor) = build_monitor();
    let connector = Arc::new(CountedConnect::default());
    let worker = grpc_worker(&registry, "grpc://engine.invalid:50051", &connector);
    let (interval, t0) = (Duration::from_secs(5), Instant::now());
    monitor.apply_pushed_load(&worker, 0, &pushed(7), t0);
    monitor.flush_pushed();
    poll_group_once(
        &monitor,
        &group(ConnectionMode::Grpc),
        interval,
        t0 + 2 * interval,
    )
    .await;
    assert_eq!(connector.tries(), 0);
    assert_eq!(monitor.poll_totals(), PollTotals::default());
}

#[tokio::test(start_paused = true)]
async fn a_grpc_worker_that_joins_a_running_group_is_not_polled() {
    let (registry, monitor) = build_monitor();
    let first = Arc::new(CountedConnect::default());
    grpc_worker(&registry, "grpc://engine-a.invalid:50051", &first);
    monitor.start_event_loop();
    tokio::time::sleep(Duration::from_millis(1)).await;
    let joined = Arc::new(CountedConnect::default());
    grpc_worker(&registry, "grpc://engine-b.invalid:50051", &joined);
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!((first.tries(), joined.tries()), (0, 0));
    monitor.stop().await;
}

#[tokio::test]
async fn a_tick_polls_an_http_worker_every_time() {
    let (registry, monitor) = build_monitor();
    let address = RefusedAddress::reserve();
    registry
        .register(ready_worker(&address.http_url(), "m"))
        .unwrap();
    let (interval, t0) = (Duration::from_secs(5), Instant::now());
    for at in [t0, t0 + interval] {
        poll_group_once(&monitor, &group(ConnectionMode::Http), interval, at).await;
    }
    let totals = monitor.poll_totals();
    let failures = totals.scrape_failures;
    let asked = totals.scrapes + failures.transport + failures.answer + failures.deadline;
    assert_eq!(asked, 2);
}

#[tokio::test]
async fn a_zmq_replacement_ahead_of_eviction_is_polled() {
    let (registry, monitor) = build_monitor();
    let zmq = |url| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .engine_connection(ScriptedAnswers::answering_loads(answer_of(0, 3)))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let first = zmq("tcp://engine-a.invalid:5555");
    first.set_status(WorkerStatus::Ready);
    let id = registry.register(Arc::clone(&first)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    monitor.apply_pushed_load(&first, 0, &pushed(7), t0);
    monitor.flush_pushed();

    let next = zmq("tcp://engine-a.invalid:5555");
    next.set_status(WorkerStatus::Ready);
    assert!(registry.replace(&id, Arc::clone(&next)));
    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval / 2,
    )
    .await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            polls: 1,
            rows: 1,
            ..PollTotals::default()
        }
    );
    let snapshot = monitor.load_state.snapshot();
    let report = snapshot.get(next.url()).expect("polled");
    assert_eq!(report.loads[0].num_running_reqs, 3);
}
