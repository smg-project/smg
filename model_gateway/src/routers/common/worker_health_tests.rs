use axum::http::StatusCode;
use openai_protocol::worker::{ResilienceUpdate, RuntimeType, WorkerType};
use smg_grpc_client::{h2, is_transport_failure};
use smg_worker::{
    health::{
        bootstrap_probe::effective_bootstrap_port_for_test, circuit_breaker::CircuitBreakerConfig,
        liveness::is_connection_code, manager::read_kv_engine_id_for_test,
        resilience::resolve_resilience,
    },
    identity::basic::{ConnectionMode, Worker, DEFAULT_BOOTSTRAP_PORT, MOONCAKE_CONNECTOR},
    settings::RetryConfig,
};

use crate::routers::{
    common::{
        kv_transfer::{kv_connector_mode, KvConnectorMode},
        retry::is_retryable_status,
    },
    grpc::{backend_client::BasicWorkerBuilder, test_engine::mock_engine_on_wire},
};

#[test]
fn a_connection_code_and_a_transport_failure_are_different_questions() {
    let answered = tonic::Status::unavailable("shutting down");
    assert!(is_connection_code(answered.code()));
    assert!(!is_transport_failure(&answered));

    // A protocol fault can share `Internal` with a worker failure.
    let fault = tonic::Status::from_error(Box::new(h2::Error::from(h2::Reason::PROTOCOL_ERROR)));
    assert_eq!(fault.code(), tonic::Code::Internal);
    assert!(is_transport_failure(&fault));
    assert!(!is_connection_code(fault.code()));

    let refused = tonic::Status::from_error(Box::new(h2::Error::from(h2::Reason::REFUSED_STREAM)));
    assert_eq!(refused.code(), tonic::Code::Unavailable);
    assert!(is_transport_failure(&refused));
    assert!(is_connection_code(refused.code()));
}

#[test]
fn partial_retryable_override_leaves_capacity_pushback_retryable() {
    let overrides = ResilienceUpdate {
        retryable_status_codes: Some(vec![500, 502]),
        ..Default::default()
    };
    let (resolved, _cb) = resolve_resilience(
        &RetryConfig::default(),
        &CircuitBreakerConfig::default(),
        true,
        true,
        &overrides,
    );

    assert!(!resolved.retryable_status_codes.contains(&429));
    assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
    // `record_outcome` skips capacity responses before consulting retryable codes,
    // so this 429 contributes no circuit-breaker sample.
    assert!(resolved.capacity_status_codes.contains(&429));
}

#[tokio::test]
async fn the_engine_id_read_answers_the_id_an_engine_reports() {
    let (url, engine) = mock_engine_on_wire("m", mock_worker::config::SchedulerWire::Vllm).await;
    let port: u16 = url
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("the mock engine's port");
    let report = |id: &str| {
        let mut patch = serde_json::Map::new();
        patch.insert("kv_engine_id".to_string(), id.into());
        mock_worker::overrides::for_port(port).patch_info(&patch);
    };
    let row = |address: &str, rank: Option<(usize, usize)>| {
        let mut builder = BasicWorkerBuilder::new(address)
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm);
        if let Some((rank, size)) = rank {
            builder = builder.dp_config(rank, size);
        }
        builder.build()
    };
    let grpc = url.replacen("http://", "grpc://", 1);
    let reported = || Ok::<_, String>(Some("eng".to_string()));

    report("eng");
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, None)).await,
        reported()
    );
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, Some((1, 2)))).await,
        reported()
    );
    assert_eq!(
        read_kv_engine_id_for_test(&row(&url, None)).await,
        reported()
    );

    report("");
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, None)).await,
        Ok(None)
    );
    engine.abort();
}

#[test]
fn the_default_port_decision_follows_the_connector_mode_the_request_path_mints() {
    for connector in [
        None,
        Some(MOONCAKE_CONNECTOR),
        Some("NixlConnector"),
        Some("MoRIIOConnector"),
        Some("LMCacheConnector"),
    ] {
        let mut builder = BasicWorkerBuilder::new("http://prefill-1:8000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm);
        if let Some(connector) = connector {
            builder = builder.kv_connector(connector);
        }
        let worker = builder.build();
        let minted = matches!(
            kv_connector_mode(connector, worker.bootstrap_host(), None, None),
            KvConnectorMode::Mooncake { port, .. } if port == u32::from(DEFAULT_BOOTSTRAP_PORT)
        );
        assert_eq!(
            effective_bootstrap_port_for_test(&worker).is_some(),
            minted,
            "{connector:?}"
        );
    }
}

#[tokio::test]
async fn get_loads_http2_transport_faults_preserve_polled_loads_unlike_engine_errors() {
    use std::{
        collections::HashMap,
        sync::{
            atomic::{AtomicU8, Ordering},
            Arc,
        },
        time::{Duration, Instant},
    };

    use smg_worker::{
        common_proto::KvEventBatch,
        connection::engine::{
            AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
        },
        health::liveness,
        load::monitor::poll_group_once_for_test,
        model_card::ModelCard,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{
            HealthCheckConfig, LoadReportSource, SchedulerLoadSnapshot, WorkerGroupKey,
            WorkerLoadResponse, WorkerStatus,
        },
    };

    #[derive(Debug)]
    struct ScriptBackend(Arc<AtomicU8>);

    fn unscripted<T>() -> Result<T, tonic::Status> {
        Err(tonic::Status::unimplemented("unscripted"))
    }

    #[async_trait::async_trait]
    impl EngineConnection for ScriptBackend {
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
            match self.0.load(Ordering::SeqCst) {
                0 => Ok(WorkerLoadResponse {
                    timestamp: String::new(),
                    version: String::new(),
                    dp_rank_count: 1,
                    dp_rank_count_unverified: false,
                    sampled_at: Some(Instant::now()),
                    loads: vec![SchedulerLoadSnapshot::default()],
                    aggregate: None,
                    source: LoadReportSource::Poll,
                }),
                1 => Err(tonic::Status::from_error(Box::new(h2::Error::from(
                    h2::Reason::PROTOCOL_ERROR,
                )))),
                2 => Err(tonic::Status::from_error(Box::new(h2::Error::from(
                    h2::Reason::ENHANCE_YOUR_CALM,
                )))),
                3 => Err(tonic::Status::internal("h2 protocol error: protocol error")),
                _ => Err(tonic::Status::resource_exhausted("busy")),
            }
        }
        async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
            unscripted()
        }
        async fn start_profile(
            &self,
            _options: &smg_worker::worker::ProfileOptions,
        ) -> Result<AdminAnswer, tonic::Status> {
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
    struct ScriptConnector(Arc<ScriptBackend>);

    #[async_trait::async_trait]
    impl EngineConnector for ScriptConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            Ok(Arc::clone(&self.0) as Arc<dyn EngineConnection>)
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("gRPC only".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let cases = [
        ("h2-protocol-error", 1u8, true),
        ("h2-enhance-your-calm", 2u8, true),
        ("engine-internal", 3u8, false),
        ("engine-resource-exhausted", 4u8, false),
    ];
    let mut workers = Vec::new();
    for (name, fault_mode, expect_stalled) in cases {
        let mode = Arc::new(AtomicU8::new(0));
        let w: Arc<dyn Worker> = Arc::new(
            smg_worker::test_support::BasicWorkerBuilder::new(format!(
                "grpc://{name}.invalid:50051"
            ))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("m"))
            .engine_connector(Arc::new(ScriptConnector(Arc::new(ScriptBackend(
                Arc::clone(&mode),
            )))))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let reg = Arc::new(WorkerRegistry::new());
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        reg.register(Arc::clone(&w)).unwrap();
        let key = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        poll_group_once_for_test(&mon, &key, Duration::from_secs(1), Instant::now()).await;
        mode.store(fault_mode, Ordering::SeqCst);
        poll_group_once_for_test(&mon, &key, Duration::from_secs(1), Instant::now()).await;
        liveness::on_transport_failure(&w, "grpc request");
        workers.push((name, w, expect_stalled));
    }

    tokio::time::sleep(Duration::from_millis(2150)).await;
    for (name, w, expect_stalled) in workers {
        assert_eq!(
            w.routing_state().stalled,
            expect_stalled,
            "{name}: stalled after stall bound"
        );
    }
}
