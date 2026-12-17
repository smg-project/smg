//! A gRPC worker's load comes from its stream alone: no tick and no join
//! asks it. An HTTP worker is asked at every tick.

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicUsize, Ordering},
};

use super::*;
use crate::{
    common_proto::{EngineLoad, KvEventBatch},
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    load::counts::PollTotals,
    test_support::RefusedAddress,
    worker::ProfileOptions,
};

/// A ZMQ engine connection answering `get_loads` from a queue.
#[derive(Debug)]
struct QueuedLoads(Mutex<VecDeque<WorkerLoadResponse>>);

impl QueuedLoads {
    fn of(answers: impl IntoIterator<Item = WorkerLoadResponse>) -> Self {
        Self(Mutex::new(answers.into_iter().collect()))
    }
}

fn unscripted<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented("unscripted"))
}

#[async_trait::async_trait]
impl EngineConnection for QueuedLoads {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unscripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        self.0
            .lock()
            .pop_front()
            .ok_or_else(|| tonic::Status::unavailable("no queued load answer"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unscripted()
    }
}

#[derive(Debug)]
struct GatedAnswer {
    response: WorkerLoadResponse,
    gate: Option<(Arc<Notify>, Arc<Notify>)>,
}

#[derive(Debug)]
struct GatedQueuedLoads {
    answers: Mutex<VecDeque<GatedAnswer>>,
}

#[async_trait::async_trait]
impl EngineConnection for GatedQueuedLoads {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unscripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        let answer = self
            .answers
            .lock()
            .pop_front()
            .ok_or_else(|| tonic::Status::unavailable("no queued load answer"))?;
        if let Some((entered, release)) = answer.gate {
            entered.notify_one();
            release.notified().await;
        }
        Ok(answer.response)
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unscripted()
    }
}

fn zmq_worker(url: &str, connection: impl EngineConnection + 'static) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .engine_connection(connection)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    worker
}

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
    let first = zmq_worker(
        "tcp://engine-a.invalid:5555",
        ScriptedAnswers::answering_loads(answer_of(0, 3)),
    );
    let id = registry.register(Arc::clone(&first)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    monitor.apply_pushed_load(&first, 0, &pushed(7), t0);
    monitor.flush_pushed();

    let next = zmq_worker(
        "tcp://engine-a.invalid:5555",
        ScriptedAnswers::answering_loads(answer_of(0, 3)),
    );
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

#[tokio::test]
async fn a_zmq_worker_suppresses_fresh_pushes_then_falls_back_when_quiet() {
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker(
        "tcp://engine-b.invalid:5555",
        ScriptedAnswers::answering_loads(answer_of(0, 3)),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    monitor.apply_pushed_load(&worker, 0, &pushed(7), t0);
    monitor.flush_pushed();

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
            suppressed: 1,
            ..PollTotals::default()
        }
    );
    let kept = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("kept across suppressed tick")
        .clone();
    assert_eq!(kept.version, "pushed");
    assert_eq!(kept.loads[0].num_running_reqs, 7);

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval,
    )
    .await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            suppressed: 1,
            fallbacks: 1,
            rows: 1,
            ..PollTotals::default()
        }
    );
    let polled = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("polled on fallback")
        .clone();
    assert_eq!(polled.loads[0].num_running_reqs, 3);
}

#[tokio::test]
async fn a_zmq_worker_falls_back_to_reconcile_historical_polled_coverage() {
    let profiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 1000,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker(
        "tcp://engine-c.invalid:5555",
        QueuedLoads::of([profiled(&[0, 1]), profiled(&[0])]),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    assert_eq!(worker.max_running_requests(), Some(16));

    let width_one = |running_requests| EngineLoad {
        running_requests,
        dp_rank_count: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &width_one(2), t0 + Duration::from_secs(1));
    monitor.flush_pushed();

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
            fallbacks: 1,
            rows: 3,
            ..PollTotals::default()
        }
    );
    assert_eq!(worker.max_running_requests(), Some(8));
    let reconciled = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("reconciled")
        .clone();
    assert_eq!((reconciled.loads.len(), reconciled.dp_rank_count), (1, 1));
    assert!(reconciled.lists_every_rank());

    monitor.apply_pushed_load(
        &worker,
        0,
        &width_one(4),
        t0 + interval / 2 + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval,
    )
    .await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            polls: 1,
            fallbacks: 1,
            suppressed: 1,
            rows: 3,
            ..PollTotals::default()
        }
    );
    let after = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("suppressed after reconcile")
        .clone();
    assert_eq!(after.loads[0].num_running_reqs, 4);
    assert!(after.lists_every_rank());
}

#[tokio::test]
async fn a_zmq_partial_fallback_poll_preserves_current_stream_rank_membership() {
    let partial_rank_1 = WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            max_total_num_tokens: 1000,
            num_resident_tokens: Some(40),
            ..Default::default()
        }],
        dp_rank_count: 2,
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker(
        "tcp://engine-d.invalid:5555",
        ScriptedAnswers::answering_loads(partial_rank_1),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    let width_two = |resident| EngineLoad {
        dp_rank_count: Some(2),
        num_resident_tokens: Some(resident),
        ..Default::default()
    };

    monitor.apply_pushed_load(&worker, 0, &width_two(10), t0);
    monitor.flush_pushed();
    monitor.note_stream_opened(&worker);
    monitor.apply_pushed_load(&worker, 1, &width_two(20), t0 + interval / 2);
    monitor.flush_pushed();

    // Rank 0 is stale at `t0 + interval`, so the tick runs a partial fallback poll for rank 1.
    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval,
    )
    .await;
    assert_eq!(monitor.poll_totals().fallbacks, 1);

    monitor.apply_pushed_load(
        &worker,
        0,
        &width_two(30),
        t0 + interval + Duration::from_secs(1),
    );
    monitor.flush_pushed();

    let report = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("published complete set")
        .clone();
    assert_eq!((report.loads.len(), report.dp_rank_count), (2, 2));
    assert!(report.lists_every_rank());
    assert_eq!(report.total_resident_tokens(), Some(70));
}

#[tokio::test]
async fn a_native_zmq_worker_reconciles_width_reduction_without_kv_capacity() {
    let native = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker(
        "tcp://engine-e.invalid:5555",
        QueuedLoads::of([native(&[0, 1]), native(&[0])]),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    assert_eq!(worker.max_running_requests(), Some(16));

    let width_one = |running_requests| EngineLoad {
        running_requests,
        dp_rank_count: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &width_one(2), t0 + Duration::from_secs(1));
    monitor.flush_pushed();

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
            fallbacks: 1,
            rows: 3,
            ..PollTotals::default()
        }
    );
    assert_eq!(worker.max_running_requests(), Some(8));
    let reconciled = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("reconciled")
        .clone();
    assert_eq!((reconciled.loads.len(), reconciled.dp_rank_count), (1, 1));
    assert!(reconciled.lists_every_rank());

    monitor.apply_pushed_load(
        &worker,
        0,
        &width_one(4),
        t0 + interval / 2 + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    let pushed_after = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("pushed after reconcile")
        .clone();
    assert_eq!(
        (pushed_after.loads.len(), pushed_after.dp_rank_count),
        (1, 1)
    );
    assert!(pushed_after.lists_every_rank());

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval,
    )
    .await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            polls: 1,
            fallbacks: 1,
            suppressed: 1,
            rows: 3,
            ..PollTotals::default()
        }
    );
    let after = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("suppressed after reconcile")
        .clone();
    assert_eq!(after.loads[0].num_running_reqs, 4);
    assert!(after.lists_every_rank());
}

#[tokio::test]
async fn a_confirmed_poll_preserves_rank_generation_for_subsequent_mixed_reopen() {
    let profiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 1000,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker(
        "tcp://engine-f.invalid:5555",
        QueuedLoads::of([profiled(&[0, 1]), profiled(&[0])]),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    monitor.apply_pushed_load(
        &worker,
        0,
        &EngineLoad {
            dp_rank_count: Some(1),
            max_running_requests: 8,
            ..Default::default()
        },
        t0 + Duration::from_secs(1),
    );
    monitor.flush_pushed();

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval / 2,
    )
    .await;
    assert_eq!(worker.max_running_requests(), Some(8));

    monitor.note_stream_opened(&worker);
    let new_frontend = EngineLoad {
        dp_rank_count: Some(2),
        max_running_requests: 4,
        ..Default::default()
    };
    monitor.apply_pushed_load(
        &worker,
        1,
        &new_frontend,
        t0 + interval / 2 + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    let mixed = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("mixed set")
        .clone();
    assert_eq!((mixed.loads.len(), mixed.dp_rank_count), (2, 3));
    assert!(!mixed.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(8));

    monitor.apply_pushed_load(
        &worker,
        2,
        &new_frontend,
        t0 + interval / 2 + Duration::from_secs(2),
    );
    monitor.flush_pushed();
    let retired = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("retired old rank")
        .clone();
    let ranks: Vec<i32> = retired.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(ranks, vec![1, 2]);
    assert_eq!((retired.loads.len(), retired.dp_rank_count), (2, 2));
    assert!(retired.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(8));
}

#[tokio::test]
async fn an_in_flight_confirmation_cannot_republish_ranks_retired_by_a_newer_stream() {
    let unprofiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let connection = GatedQueuedLoads {
        answers: Mutex::new(VecDeque::from([
            GatedAnswer {
                response: unprofiled(&[0, 1, 2]),
                gate: None,
            },
            GatedAnswer {
                response: unprofiled(&[0, 1]),
                gate: Some((Arc::clone(&entered), Arc::clone(&release))),
            },
        ])),
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker("tcp://engine-g.invalid:5555", connection);
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    assert_eq!(worker.max_running_requests(), Some(24));

    let width_two = EngineLoad {
        dp_rank_count: Some(2),
        max_running_requests: 8,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &width_two, t0 + Duration::from_secs(1));
    monitor.apply_pushed_load(&worker, 1, &width_two, t0 + Duration::from_secs(1));
    monitor.flush_pushed();

    let asked = t0 + interval / 2;
    let zmq_group = group(ConnectionMode::Zmq);
    let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
    tokio::pin!(poll);
    tokio::select! {
        () = &mut poll => panic!("confirming poll finished without calling get_loads"),
        () = entered.notified() => {}
    }
    monitor.note_stream_opened(&worker);
    monitor.apply_pushed_load(
        &worker,
        0,
        &EngineLoad {
            dp_rank_count: Some(1),
            max_running_requests: 8,
            ..Default::default()
        },
        asked + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(worker.max_running_requests(), Some(8));
    release.notify_one();
    poll.await;

    let published = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("published")
        .clone();
    let ranks: Vec<i32> = published.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(ranks, vec![0]);
    assert_eq!((published.loads.len(), published.dp_rank_count), (1, 1));
    assert!(published.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(8));

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        asked + Duration::from_secs(2),
    )
    .await;
    assert_eq!(monitor.poll_totals().suppressed, 1);
}

#[tokio::test]
async fn a_poll_only_zmq_worker_shrinks_learned_width_without_kv_capacity() {
    let native = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let unpinned = zmq_worker(
        "tcp://engine-h.invalid:5555",
        QueuedLoads::of([native(&[0, 1]), native(&[0])]),
    );
    let declared: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://engine-i.invalid:5555")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .zmq_engine_group(2)
            .engine_connection(QueuedLoads::of([native(&[0, 1]), native(&[0])]))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    declared.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&unpinned)).unwrap();
    registry.register(Arc::clone(&declared)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    assert_eq!(unpinned.max_running_requests(), Some(16));
    assert_eq!(declared.max_running_requests(), Some(16));

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval,
    )
    .await;
    let snapshot = monitor.load_state.snapshot();
    let shrunk = snapshot.get(unpinned.url()).expect("shrunk").clone();
    assert_eq!((shrunk.loads.len(), shrunk.dp_rank_count), (1, 1));
    assert!(shrunk.lists_every_rank());
    assert_eq!(shrunk.verified_dp_rank_count(), Some(1));
    assert_eq!(unpinned.max_running_requests(), Some(8));

    let kept = snapshot
        .get(declared.url())
        .expect("declared width kept")
        .clone();
    assert_eq!((kept.loads.len(), kept.dp_rank_count), (1, 2));
    assert!(!kept.lists_every_rank());
    assert_eq!(declared.max_running_requests(), Some(16));
}

#[tokio::test]
async fn a_delayed_zmq_poll_cannot_confirm_a_rank_set_mixed_across_streams() {
    let unprofiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let connection = GatedQueuedLoads {
        answers: Mutex::new(VecDeque::from([
            GatedAnswer {
                response: unprofiled(&[0, 1, 2]),
                gate: None,
            },
            GatedAnswer {
                response: unprofiled(&[0, 1]),
                gate: Some((Arc::clone(&entered), Arc::clone(&release))),
            },
        ])),
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker("tcp://engine-j.invalid:5555", connection);
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
    assert_eq!(worker.max_running_requests(), Some(24));

    let width_two = |running_requests| EngineLoad {
        running_requests,
        dp_rank_count: Some(2),
        max_running_requests: 8,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &width_two(1), t0 + Duration::from_secs(1));
    monitor.flush_pushed();

    let asked = t0 + interval + Duration::from_secs(2);
    let zmq_group = group(ConnectionMode::Zmq);
    let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
    tokio::pin!(poll);
    tokio::select! {
        () = &mut poll => panic!("fallback poll finished without calling get_loads"),
        () = entered.notified() => {}
    }
    monitor.note_stream_opened(&worker);
    monitor.apply_pushed_load(&worker, 1, &width_two(2), asked + Duration::from_secs(1));
    monitor.flush_pushed();
    release.notify_one();
    poll.await;

    let after_poll = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after delayed poll")
        .clone();
    assert_eq!((after_poll.loads.len(), after_poll.dp_rank_count), (2, 3));
    assert!(!after_poll.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(24));

    monitor.apply_pushed_load(&worker, 1, &width_two(3), asked + Duration::from_secs(2));
    monitor.flush_pushed();
    let after_push = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after subsequent rank-1 push")
        .clone();
    assert_eq!((after_push.loads.len(), after_push.dp_rank_count), (2, 3));
    assert!(!after_push.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(24));

    monitor.apply_pushed_load(&worker, 2, &width_two(4), asked + Duration::from_secs(3));
    monitor.flush_pushed();
    let retired = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after rank-2 push retires stale rank 0")
        .clone();
    let ranks: Vec<i32> = retired.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(ranks, vec![1, 2]);
    assert_eq!((retired.loads.len(), retired.dp_rank_count), (2, 2));
    assert!(retired.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(16));
}

#[tokio::test]
async fn a_fresh_verified_zmq_remap_retires_obsolete_ranks() {
    let unprofiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (registry, monitor) = build_monitor();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    // Same-width remap: [0, 1] -> reopen -> push [2] -> fresh verified [1, 2].
    let same_width = zmq_worker(
        "tcp://engine-k.invalid:5555",
        QueuedLoads::of([unprofiled(&[1, 2])]),
    );
    registry.register(Arc::clone(&same_width)).unwrap();
    let width_of = |n| EngineLoad {
        dp_rank_count: Some(n),
        max_running_requests: 8,
        ..Default::default()
    };
    monitor.apply_pushed_load(&same_width, 0, &width_of(2), t0);
    monitor.apply_pushed_load(&same_width, 1, &width_of(2), t0);
    monitor.flush_pushed();
    monitor.note_stream_opened(&same_width);
    monitor.apply_pushed_load(&same_width, 2, &width_of(2), t0 + Duration::from_secs(1));
    monitor.flush_pushed();

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + Duration::from_secs(2),
    )
    .await;
    let after_poll = monitor
        .load_state
        .snapshot()
        .get(same_width.url())
        .expect("verified remap poll")
        .clone();
    let poll_ranks: Vec<i32> = after_poll.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(poll_ranks, vec![1, 2]);
    assert_eq!((after_poll.loads.len(), after_poll.dp_rank_count), (2, 2));
    assert!(after_poll.lists_every_rank());
    assert_eq!(after_poll.verified_dp_rank_count(), Some(2));
    assert!(!monitor.has_receipt(same_width.url(), 0));

    monitor.apply_pushed_load(&same_width, 2, &width_of(2), t0 + Duration::from_secs(3));
    monitor.flush_pushed();
    let after_push = monitor
        .load_state
        .snapshot()
        .get(same_width.url())
        .expect("post-remap push")
        .clone();
    let push_ranks: Vec<i32> = after_push.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(push_ranks, vec![1, 2]);
    assert_eq!((after_push.loads.len(), after_push.dp_rank_count), (2, 2));
    assert!(after_push.lists_every_rank());

    // Subsequent reopen onto [3, 4] stays partial until both new ranks arrive.
    monitor.note_stream_opened(&same_width);
    monitor.apply_pushed_load(&same_width, 3, &width_of(2), t0 + Duration::from_secs(4));
    monitor.flush_pushed();
    let mixed = monitor
        .load_state
        .snapshot()
        .get(same_width.url())
        .expect("mixed after second reopen")
        .clone();
    assert_eq!((mixed.loads.len(), mixed.dp_rank_count), (3, 4));
    assert!(!mixed.lists_every_rank());

    // Narrower remap with an idle surviving rank holding an older pushed_width:
    // [0, 1, 2] at width 3 -> reopen -> push [0] at width 2 -> fresh verified [0, 1].
    let narrow = zmq_worker(
        "tcp://engine-k2.invalid:5555",
        QueuedLoads::of([unprofiled(&[0, 1])]),
    );
    registry.register(Arc::clone(&narrow)).unwrap();
    for rank in [0, 1, 2] {
        monitor.apply_pushed_load(&narrow, rank, &width_of(3), t0);
    }
    monitor.flush_pushed();
    assert_eq!(narrow.max_running_requests(), Some(24));
    monitor.note_stream_opened(&narrow);
    monitor.apply_pushed_load(&narrow, 0, &width_of(2), t0 + Duration::from_secs(1));
    monitor.flush_pushed();

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        t0 + interval + Duration::from_secs(2),
    )
    .await;
    let shrunk = monitor
        .load_state
        .snapshot()
        .get(narrow.url())
        .expect("verified narrow remap")
        .clone();
    let shrunk_ranks: Vec<i32> = shrunk.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(shrunk_ranks, vec![0, 1]);
    assert_eq!((shrunk.loads.len(), shrunk.dp_rank_count), (2, 2));
    assert!(shrunk.lists_every_rank());
    assert_eq!(narrow.max_running_requests(), Some(16));

    monitor.apply_pushed_load(
        &narrow,
        0,
        &width_of(2),
        t0 + interval + Duration::from_secs(3),
    );
    monitor.flush_pushed();
    let after_narrow_push = monitor
        .load_state
        .snapshot()
        .get(narrow.url())
        .expect("post-narrow-remap push")
        .clone();
    let after_narrow_ranks: Vec<i32> = after_narrow_push.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(after_narrow_ranks, vec![0, 1]);
    assert_eq!(
        (
            after_narrow_push.loads.len(),
            after_narrow_push.dp_rank_count
        ),
        (2, 2)
    );
    assert!(after_narrow_push.lists_every_rank());
}

#[tokio::test]
async fn a_same_stream_push_during_a_verified_zmq_poll_keeps_the_set_complete() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let fallback_answer = WorkerLoadResponse {
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                max_total_num_tokens: 0,
                num_resident_tokens: Some(30),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                max_total_num_tokens: 0,
                num_resident_tokens: Some(20),
                ..Default::default()
            },
        ],
        dp_rank_count: 2,
        ..Default::default()
    };
    let connection = GatedQueuedLoads {
        answers: Mutex::new(VecDeque::from([GatedAnswer {
            response: fallback_answer,
            gate: Some((Arc::clone(&entered), Arc::clone(&release))),
        }])),
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker("tcp://engine-l.invalid:5555", connection);
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    let width_two = |resident| EngineLoad {
        dp_rank_count: Some(2),
        num_resident_tokens: Some(resident),
        ..Default::default()
    };

    monitor.apply_pushed_load(&worker, 0, &width_two(10), t0);
    monitor.flush_pushed();
    monitor.note_stream_opened(&worker);
    monitor.apply_pushed_load(&worker, 1, &width_two(20), t0 + interval / 2);
    monitor.flush_pushed();
    let mixed = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("mixed before fallback")
        .clone();
    assert_eq!((mixed.loads.len(), mixed.dp_rank_count), (2, 3));
    assert_eq!(mixed.total_resident_tokens(), None);

    let asked = t0 + interval;
    let zmq_group = group(ConnectionMode::Zmq);
    let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
    tokio::pin!(poll);
    tokio::select! {
        () = &mut poll => panic!("fallback poll finished without calling get_loads"),
        () = entered.notified() => {}
    }
    // Ordinary same-stream update while the verified fallback poll is in flight.
    monitor.apply_pushed_load(&worker, 1, &width_two(40), asked + Duration::from_secs(1));
    monitor.flush_pushed();
    release.notify_one();
    poll.await;

    let after_poll = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after verified fallback")
        .clone();
    assert_eq!((after_poll.loads.len(), after_poll.dp_rank_count), (2, 2));
    assert!(after_poll.lists_every_rank());
    assert_eq!(after_poll.total_resident_tokens(), Some(70));

    monitor.apply_pushed_load(&worker, 1, &width_two(50), asked + Duration::from_secs(2));
    monitor.flush_pushed();
    let after_push = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after same-stream push")
        .clone();
    assert_eq!((after_push.loads.len(), after_push.dp_rank_count), (2, 2));
    assert!(after_push.lists_every_rank());
    assert_eq!(after_push.total_resident_tokens(), Some(80));
}

#[tokio::test]
async fn a_delayed_zmq_poll_keeps_a_mixed_stream_report_partial_even_at_matching_coverage() {
    let unprofiled = |rows: &[(i32, i32)]| WorkerLoadResponse {
        loads: rows
            .iter()
            .map(|&(dp_rank, max_running_requests)| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(rows.len()).unwrap(),
        ..Default::default()
    };
    let width_slots = |width, max_running_requests| EngineLoad {
        dp_rank_count: Some(width),
        max_running_requests,
        ..Default::default()
    };

    // Case A: two-rank coverage [0(16), 1(4)], delayed poll races reopen onto [1(16), 2(4)].
    {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let two = unprofiled(&[(0, 16), (1, 4)]);
        let connection = GatedQueuedLoads {
            answers: Mutex::new(VecDeque::from([
                GatedAnswer {
                    response: two.clone(),
                    gate: None,
                },
                GatedAnswer {
                    response: two,
                    gate: Some((Arc::clone(&entered), Arc::clone(&release))),
                },
            ])),
        };
        let (registry, monitor) = build_monitor();
        let worker = zmq_worker("tcp://engine-m.invalid:5555", connection);
        registry.register(Arc::clone(&worker)).unwrap();
        let (interval, t0) = (Duration::from_secs(10), Instant::now());

        poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
        assert_eq!(worker.max_running_requests(), Some(20));

        monitor.apply_pushed_load(&worker, 0, &width_slots(2, 16), t0 + Duration::from_secs(1));
        monitor.flush_pushed();

        let asked = t0 + interval + Duration::from_secs(2);
        let zmq_group = group(ConnectionMode::Zmq);
        let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
        tokio::pin!(poll);
        tokio::select! {
            () = &mut poll => panic!("fallback poll finished without calling get_loads"),
            () = entered.notified() => {}
        }
        monitor.note_stream_opened(&worker);
        monitor.apply_pushed_load(
            &worker,
            1,
            &width_slots(2, 16),
            asked + Duration::from_secs(1),
        );
        monitor.flush_pushed();
        assert_eq!(worker.max_running_requests(), Some(20));
        release.notify_one();
        poll.await;

        let after_poll = monitor
            .load_state
            .snapshot()
            .get(worker.url())
            .expect("after delayed two-rank poll")
            .clone();
        assert_eq!((after_poll.loads.len(), after_poll.dp_rank_count), (2, 3));
        assert!(!after_poll.lists_every_rank());
        assert_eq!(worker.max_running_requests(), Some(20));

        monitor.apply_pushed_load(
            &worker,
            1,
            &width_slots(2, 16),
            asked + Duration::from_secs(2),
        );
        monitor.flush_pushed();
        let after_push = monitor
            .load_state
            .snapshot()
            .get(worker.url())
            .expect("after subsequent rank-1 push")
            .clone();
        assert_eq!((after_push.loads.len(), after_push.dp_rank_count), (2, 3));
        assert!(!after_push.lists_every_rank());
        assert_eq!(worker.max_running_requests(), Some(20));

        monitor.apply_pushed_load(
            &worker,
            2,
            &width_slots(2, 4),
            asked + Duration::from_secs(3),
        );
        monitor.flush_pushed();
        let retired = monitor
            .load_state
            .snapshot()
            .get(worker.url())
            .expect("after rank-2 push")
            .clone();
        let ranks: Vec<i32> = retired.loads.iter().map(|r| r.dp_rank).collect();
        assert_eq!(ranks, vec![1, 2]);
        assert_eq!((retired.loads.len(), retired.dp_rank_count), (2, 2));
        assert!(retired.lists_every_rank());
        assert_eq!(worker.max_running_requests(), Some(20));
    }

    // Case B: three-rank coverage [0(16), 1(4), 2(4)] where rank 2 never pushed;
    // the delayed poll merges 3 rows while only 2 rows sit on file.
    {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let three = unprofiled(&[(0, 16), (1, 4), (2, 4)]);
        let connection = GatedQueuedLoads {
            answers: Mutex::new(VecDeque::from([
                GatedAnswer {
                    response: three.clone(),
                    gate: None,
                },
                GatedAnswer {
                    response: three,
                    gate: Some((Arc::clone(&entered), Arc::clone(&release))),
                },
            ])),
        };
        let (registry, monitor) = build_monitor();
        let worker = zmq_worker("tcp://engine-m2.invalid:5555", connection);
        registry.register(Arc::clone(&worker)).unwrap();
        let (interval, t0) = (Duration::from_secs(10), Instant::now());

        poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
        assert_eq!(worker.max_running_requests(), Some(24));

        monitor.apply_pushed_load(&worker, 0, &width_slots(3, 16), t0 + Duration::from_secs(1));
        monitor.flush_pushed();

        let asked = t0 + interval + Duration::from_secs(2);
        let zmq_group = group(ConnectionMode::Zmq);
        let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
        tokio::pin!(poll);
        tokio::select! {
            () = &mut poll => panic!("fallback poll finished without calling get_loads"),
            () = entered.notified() => {}
        }
        monitor.note_stream_opened(&worker);
        monitor.apply_pushed_load(
            &worker,
            1,
            &width_slots(3, 16),
            asked + Duration::from_secs(1),
        );
        monitor.flush_pushed();
        release.notify_one();
        poll.await;

        let after_poll = monitor
            .load_state
            .snapshot()
            .get(worker.url())
            .expect("after delayed three-rank poll")
            .clone();
        assert_eq!((after_poll.loads.len(), after_poll.dp_rank_count), (3, 4));
        assert!(!after_poll.lists_every_rank());
        assert_eq!(worker.max_running_requests(), Some(24));
    }
}

#[tokio::test]
async fn a_narrow_push_below_declared_width_cannot_drop_a_full_width_poll() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let two_ranks = WorkerLoadResponse {
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                max_running_requests: 8,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                max_running_requests: 8,
                ..Default::default()
            },
        ],
        dp_rank_count: 2,
        ..Default::default()
    };
    let connection = GatedQueuedLoads {
        answers: Mutex::new(VecDeque::from([
            GatedAnswer {
                response: two_ranks.clone(),
                gate: Some((Arc::clone(&entered), Arc::clone(&release))),
            },
            GatedAnswer {
                response: two_ranks,
                gate: None,
            },
        ])),
    };
    let (registry, monitor) = build_monitor();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://engine-n.invalid:5555")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .zmq_engine_group(2)
            .engine_connection(connection)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).unwrap();

    let (interval, asked) = (Duration::from_secs(10), Instant::now());
    let zmq_group = group(ConnectionMode::Zmq);
    let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
    tokio::pin!(poll);
    tokio::select! {
        () = &mut poll => panic!("initial poll finished without calling get_loads"),
        () = entered.notified() => {}
    }
    monitor.apply_pushed_load(
        &worker,
        0,
        &EngineLoad {
            dp_rank_count: Some(1),
            max_running_requests: 8,
            ..Default::default()
        },
        asked + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    release.notify_one();
    poll.await;

    let published = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("published full-width poll")
        .clone();
    let ranks: Vec<i32> = published.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(ranks, vec![0, 1]);
    assert_eq!((published.loads.len(), published.dp_rank_count), (2, 2));
    assert!(published.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(16));

    // A fresh narrow push below declared width must still trigger fallback polling
    // rather than suppressing the poll and leaving rank 1 missing indefinitely.
    monitor.apply_pushed_load(
        &worker,
        0,
        &EngineLoad {
            dp_rank_count: Some(1),
            max_running_requests: 8,
            ..Default::default()
        },
        asked + Duration::from_secs(2),
    );
    monitor.flush_pushed();
    let partial = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("partial push")
        .clone();
    assert_eq!((partial.loads.len(), partial.dp_rank_count), (1, 2));
    assert!(!partial.lists_every_rank());

    poll_group_once(
        &monitor,
        &group(ConnectionMode::Zmq),
        interval,
        asked + interval / 2,
    )
    .await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            polls: 1,
            fallbacks: 1,
            rows: 4,
            ..PollTotals::default()
        }
    );
    let recovered = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("fallback poll restores missing rank")
        .clone();
    let recovered_ranks: Vec<i32> = recovered.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(recovered_ranks, vec![0, 1]);
    assert_eq!((recovered.loads.len(), recovered.dp_rank_count), (2, 2));
    assert!(recovered.lists_every_rank());
}

#[tokio::test]
async fn a_reopen_during_an_in_flight_poll_prevents_retiring_ranks_before_the_new_stream_pushes() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let narrow_profiled = WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            max_total_num_tokens: 1000,
            max_running_requests: 8,
            ..Default::default()
        }],
        dp_rank_count: 1,
        ..Default::default()
    };
    let connection = GatedQueuedLoads {
        answers: Mutex::new(VecDeque::from([GatedAnswer {
            response: narrow_profiled,
            gate: Some((Arc::clone(&entered), Arc::clone(&release))),
        }])),
    };
    let (registry, monitor) = build_monitor();
    let worker = zmq_worker("tcp://engine-o.invalid:5555", connection);
    registry.register(Arc::clone(&worker)).unwrap();
    let (interval, t0) = (Duration::from_secs(10), Instant::now());
    let width_two = EngineLoad {
        dp_rank_count: Some(2),
        max_running_requests: 8,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &width_two, t0);
    monitor.apply_pushed_load(&worker, 1, &width_two, t0);
    monitor.flush_pushed();
    assert_eq!(worker.max_running_requests(), Some(16));

    let asked = t0 + interval + Duration::from_secs(1);
    let zmq_group = group(ConnectionMode::Zmq);
    let poll = poll_group_once(&monitor, &zmq_group, interval, asked);
    tokio::pin!(poll);
    tokio::select! {
        () = &mut poll => panic!("fallback poll finished without calling get_loads"),
        () = entered.notified() => {}
    }
    // Stream reopens while the narrow poll from the previous stream is in flight.
    monitor.note_stream_opened(&worker);
    release.notify_one();
    poll.await;

    monitor.apply_pushed_load(&worker, 0, &width_two, asked + Duration::from_secs(1));
    monitor.flush_pushed();
    let after_push = monitor
        .load_state
        .snapshot()
        .get(worker.url())
        .expect("after push on reopened stream")
        .clone();
    let ranks: Vec<i32> = after_push.loads.iter().map(|r| r.dp_rank).collect();
    assert_eq!(ranks, vec![0, 1]);
    assert_eq!((after_push.loads.len(), after_push.dp_rank_count), (2, 2));
    assert!(after_push.lists_every_rank());
    assert_eq!(worker.max_running_requests(), Some(16));
}

#[tokio::test]
async fn connection_mode_change_and_reregistration_at_same_url_isolate_load_sources() {
    let unprofiled = |ranks: &[i32]| WorkerLoadResponse {
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_total_num_tokens: 0,
                max_running_requests: 8,
                ..Default::default()
            })
            .collect(),
        dp_rank_count: i32::try_from(ranks.len()).unwrap(),
        ..Default::default()
    };
    let (interval, t0) = (Duration::from_secs(10), Instant::now());

    // Grpc -> Zmq replacement ahead of eviction: new ZMQ worker is polled, not suppressed.
    {
        let (registry, monitor) = build_monitor();
        let connector = Arc::new(CountedConnect::default());
        let old_grpc = grpc_worker(&registry, "tcp://mode-a.invalid:5555", &connector);
        let id = registry.get_id_by_url(old_grpc.url()).unwrap();
        monitor.apply_pushed_load(&old_grpc, 0, &pushed(7), t0);
        monitor.flush_pushed();

        let next_zmq = zmq_worker(
            old_grpc.url(),
            ScriptedAnswers::answering_loads(answer_of(0, 3)),
        );
        assert!(registry.replace(&id, Arc::clone(&next_zmq)));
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
        monitor.evict_worker_loads(&old_grpc);
        monitor.flush_pending_evictions();
        let report = monitor
            .load_state
            .snapshot()
            .get(next_zmq.url())
            .expect("ZMQ replacement kept after old eviction")
            .clone();
        assert_eq!(report.loads[0].num_running_reqs, 3);
    }

    // Zmq -> Grpc replacement ahead of eviction: new gRPC worker is never polled and
    // inherits no polled coverage from its ZMQ predecessor.
    {
        let (registry, monitor) = build_monitor();
        let old_zmq = zmq_worker(
            "tcp://mode-b.invalid:5555",
            QueuedLoads::of([unprofiled(&[0, 1])]),
        );
        let id = registry.register(Arc::clone(&old_zmq)).unwrap();
        poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
        assert_eq!(old_zmq.max_running_requests(), Some(16));

        let connector = Arc::new(CountedConnect::default());
        let next_grpc: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(old_zmq.url())
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        next_grpc.set_status(WorkerStatus::Ready);
        assert!(registry.replace(&id, Arc::clone(&next_grpc)));
        poll_group_once(
            &monitor,
            &group(ConnectionMode::Grpc),
            interval,
            t0 + interval,
        )
        .await;
        assert_eq!(connector.tries(), 0);
        monitor.apply_pushed_load(
            &next_grpc,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                max_running_requests: 8,
                ..Default::default()
            },
            t0 + interval + Duration::from_secs(1),
        );
        monitor.flush_pushed();
        let report = monitor
            .load_state
            .snapshot()
            .get(next_grpc.url())
            .expect("gRPC push")
            .clone();
        assert_eq!((report.loads.len(), report.dp_rank_count), (1, 1));
        assert!(report.lists_every_rank());
        assert_eq!(next_grpc.max_running_requests(), Some(8));
    }

    // Remove and re-register under the same URL: ZMQ successor starts fresh with no
    // inherited coverage or pushed receipts.
    {
        let (registry, monitor) = build_monitor();
        let url = "tcp://reregister.invalid:5555";
        let first = zmq_worker(url, QueuedLoads::of([unprofiled(&[0, 1])]));
        let id = registry.register(Arc::clone(&first)).unwrap();
        poll_group_once(&monitor, &group(ConnectionMode::Zmq), interval, t0).await;
        monitor.apply_pushed_load(&first, 0, &pushed(7), t0 + Duration::from_secs(1));
        monitor.flush_pushed();
        assert_eq!(first.max_running_requests(), Some(16));

        registry.remove(&id);
        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();

        let second = zmq_worker(url, QueuedLoads::of([unprofiled(&[0])]));
        registry.register(Arc::clone(&second)).unwrap();
        poll_group_once(
            &monitor,
            &group(ConnectionMode::Zmq),
            interval,
            t0 + Duration::from_secs(2),
        )
        .await;
        assert_eq!(monitor.poll_totals().suppressed, 0);
        let report = monitor
            .load_state
            .snapshot()
            .get(url)
            .expect("re-registered ZMQ polled")
            .clone();
        assert_eq!((report.loads.len(), report.dp_rank_count), (1, 1));
        assert!(report.lists_every_rank());
        assert_eq!(second.max_running_requests(), Some(8));
    }
}
