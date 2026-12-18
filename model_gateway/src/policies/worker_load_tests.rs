//! The gateway's cases over the worker's load monitor: they read the gateway
//! beside it (the gateway's own connector, polling an engine on the wire, and
//! the gateway's rank policy), so they stay with the gateway.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, RuntimeType, WorkerGroupKey, WorkerType},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    load::monitor::poll_group_once_for_test,
    test_support::LoadReaders,
};

use crate::{
    policies::{DPRankLoadPolicy, MinimumTokensPolicy},
    routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

/// One canned gRPC engine of two ranks: its port, a monitor that has polled
/// nothing, the two rank workers registered beside it, and their group.
async fn one_engine_of_two_ranks() -> (
    u16,
    Arc<WorkerMonitor>,
    [Arc<dyn Worker>; 2],
    WorkerGroupKey,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let cfg = Arc::new(mock_worker::config::Config {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        model_id: "a".to_string(),
        tokenizer_path: "a".to_string(),
        gen_delay: Duration::ZERO,
        output_tokens: 3,
        realistic: false,
        ..mock_worker::config::Config::default()
    });
    // A port an earlier test's engine served on keeps that engine's
    // overrides; this engine starts from fresh ones.
    mock_worker::overrides::fresh_for_port(port);
    #[expect(
        clippy::disallowed_methods,
        reason = "test engine: the server task lives for the test process"
    )]
    let _engine = tokio::spawn(mock_worker::grpc::serve_with_listener(cfg, listener));
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        registry.clone(),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let rank_worker = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("a"))
                .dp_config(rank, 2)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let workers = [rank_worker(0), rank_worker(1)];
    for worker in &workers {
        registry.register(Arc::clone(worker)).unwrap();
    }
    let key = WorkerGroupKey {
        model_id: "a".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    (port, monitor, workers, key)
}

/// A gRPC engine pushes its load on its stream: a tick sends it no
/// `GetLoads`, and none of its rank workers has a report from the tick.
#[tokio::test]
async fn the_rank_workers_of_one_grpc_engine_are_not_polled() {
    let (port, monitor, workers, key) = one_engine_of_two_ranks().await;
    let polls_before = mock_worker::overrides::for_port(port).loads_polls();
    poll_group_once_for_test(&monitor, &key, Duration::from_secs(10), Instant::now()).await;
    assert_eq!(
        mock_worker::overrides::for_port(port).loads_polls() - polls_before,
        0,
        "no GetLoads for a gRPC engine"
    );

    let snapshot = monitor.load_snapshot();
    for worker in &workers {
        assert!(
            snapshot.get(worker.url()).is_none(),
            "a tick gives no report: {}",
            worker.url()
        );
    }
}

/// The minimum-tokens policy forwards its pick to the monitor's rank cache,
/// which only a poll feeds: a gRPC engine's rank workers have no entry
/// after a tick, so no rank is picked, as with a policy that has no cache.
#[tokio::test]
async fn the_minimum_tokens_policy_finds_no_rank_of_a_grpc_engine() {
    let (_port, monitor, workers, key) = one_engine_of_two_ranks().await;
    let policy = MinimumTokensPolicy::new(Some(Arc::clone(&monitor.worker_load_manager)));
    let pick = |rank: usize| policy.select_dp_rank(workers[rank].as_ref(), 100);

    poll_group_once_for_test(&monitor, &key, Duration::from_secs(10), Instant::now()).await;
    assert_eq!((pick(0), pick(1)), (None, None));
    let blind = MinimumTokensPolicy::new(None);
    assert_eq!(blind.select_dp_rank(workers[0].as_ref(), 100), None);
}
