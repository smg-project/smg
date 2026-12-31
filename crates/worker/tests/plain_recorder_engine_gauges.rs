//! Hosts using a plain Prometheus recorder (without `WorkerSeries` installed)
//! rely on `-1` sentinel writes to clear removed workers' engine gauges.

#![cfg(feature = "test-util")]

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    common_proto::KvEventBatch,
    connection::engine::{AdminAnswer, EngineConnection, HealthAnswer, LoadRecordStream},
    identity::basic::{ConnectionMode, Worker},
    load::{
        inflight::WorkerLoadGuard,
        monitor::poll_group_once_for_test,
        port::{LoadSink, PollMode, PolledMember, PolledRanks},
    },
    metrics::writers::{is_interned, Metrics as WorkerMetrics, PD_ADMISSION_WINDOW},
    model_card::ModelCard,
    test_support::{
        no_health_check, ready_worker, BasicWorkerBuilder, LoadReaders, WorkerMonitor,
        WorkerRegistry,
    },
    worker::{
        LoadRecord, LoadTelemetry, ProfileOptions, SchedulerLoadSnapshot, WorkerGroupKey,
        WorkerLoadResponse, WorkerStatus, WorkerType,
    },
};

struct NoopSink;

impl LoadSink for NoopSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}

    fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
        PollMode::Suppressed
    }

    fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
        PolledRanks::default()
    }

    fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
        Vec::new()
    }

    fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}

    fn forget(&self, _: &Arc<dyn Worker>) {}

    fn reset(&self) {}
}

struct SampleRecord {
    running_reqs: i32,
}

impl LoadRecord for SampleRecord {
    fn age(&self) -> Duration {
        Duration::ZERO
    }

    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }

    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: self.running_reqs,
            ..Default::default()
        }
    }

    fn values_sent(&self) -> usize {
        0
    }

    fn engine_silence(&self) -> Option<Duration> {
        None
    }

    fn reports_every_step(&self) -> bool {
        false
    }

    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

#[derive(Debug)]
struct StaticLoads(WorkerLoadResponse);

#[async_trait]
impl EngineConnection for StaticLoads {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        Ok(self.0.clone())
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn subscribe_kv_events(
        &self,
        _: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in test"))
    }
}

fn gauge_line<'a>(rendered: &'a str, name: &str, url: &str) -> Option<&'a str> {
    let worker = format!("worker=\"{url}\"");
    rendered.lines().find(|line| {
        line.strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('{'))
            && line.contains(&worker)
    })
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removal_eviction_and_stop_clear_gauges_on_a_plain_recorder() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::set_global_recorder(recorder).expect("install plain Prometheus recorder");

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(NoopSink),
        60,
        false,
        false,
    ));
    monitor.start_event_loop();

    let url_evict = "http://plain-evict:8080";
    let worker = ready_worker(url_evict, "m");
    let id = registry.register(Arc::clone(&worker)).expect("registered");
    monitor.apply_pushed_load(
        &worker,
        0,
        &SampleRecord { running_reqs: 4 },
        Instant::now(),
    );
    monitor.flush_pushed_for_test();
    assert!(
        gauge_line(&handle.render(), "smg_engine_running_requests", url_evict)
            .is_some_and(|l| l.ends_with(" 4"))
    );

    registry.remove(&id);
    for _ in 0..10 {
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(25)).await;
        if monitor.load_snapshot().get(url_evict).is_none() {
            break;
        }
    }
    assert!(monitor.load_snapshot().get(url_evict).is_none());
    let after_evict = handle.render();
    let line = gauge_line(&after_evict, "smg_engine_running_requests", url_evict)
        .unwrap_or_else(|| panic!("missing gauge after eviction:\n{after_evict}"));
    assert!(
        line.ends_with(" -1"),
        "removed worker gauge stayed stale after eviction on plain recorder: {line}"
    );
    assert!(!is_interned(url_evict));
    monitor.stop().await;

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        60,
        false,
        false,
    ));
    let url_stop = "grpc://plain-stop:9000";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url_stop)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .engine_connection(StaticLoads(WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    ..Default::default()
                }],
                ..Default::default()
            }))
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let id = registry.register(Arc::clone(&worker)).expect("registered");
    let group = WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    poll_group_once_for_test(&monitor, &group, Duration::from_secs(60), Instant::now()).await;
    assert!(
        gauge_line(&handle.render(), "smg_engine_running_requests", url_stop)
            .is_some_and(|l| l.ends_with(" 5"))
    );

    registry.remove(&id);
    monitor.stop().await;
    let after_stop = handle.render();
    let line = gauge_line(&after_stop, "smg_engine_running_requests", url_stop)
        .unwrap_or_else(|| panic!("missing gauge after stop:\n{after_stop}"));
    assert!(
        line.ends_with(" -1"),
        "removed worker gauge stayed stale after stop on plain recorder: {line}"
    );
    assert!(!is_interned(url_stop));

    let url_pd = "grpc://plain-pd-rebuilt:9001";
    let decode = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .label("max_running_requests", "64")
                .health_config(no_health_check())
                .build(),
        )
    };
    let first = decode(url_pd);
    let rebuilt = decode(url_pd);
    let pd_id = registry.register(Arc::clone(&first)).expect("registered");
    WorkerMetrics::set_pd_admission_window(first.as_ref(), Some(64));
    assert!(gauge_line(&handle.render(), PD_ADMISSION_WINDOW, url_pd)
        .is_some_and(|l| l.ends_with(" 64")));
    assert!(registry.replace(&pd_id, Arc::clone(&rebuilt)));
    assert!(gauge_line(&handle.render(), PD_ADMISSION_WINDOW, url_pd)
        .is_some_and(|l| l.ends_with(" 64")));
    registry.remove(&pd_id);
    let after_pd_remove = handle.render();
    let pd_line = gauge_line(&after_pd_remove, PD_ADMISSION_WINDOW, url_pd)
        .unwrap_or_else(|| panic!("missing PD window gauge after removal:\n{after_pd_remove}"));
    assert!(
        pd_line.ends_with(" 0"),
        "rebuilt decoder removed before republication kept stale window on plain recorder: {pd_line}"
    );
    assert!(!is_interned(url_pd));

    let url_unpub = "grpc://plain-pd-unpublished:9002";
    let unpub_id = registry.register(decode(url_unpub)).expect("registered");
    registry.remove(&unpub_id);
    assert!(
        gauge_line(&handle.render(), PD_ADMISSION_WINDOW, url_unpub).is_none(),
        "removing an unpublished decoder must not mint a zero PD window gauge"
    );

    let url_rk_idle = "http://plain-rk-idle:8080";
    let rk_idle_id = registry
        .register(ready_worker(url_rk_idle, "m"))
        .expect("registered");
    registry.remove(&rk_idle_id);
    assert!(
        gauge_line(
            &handle.render(),
            "smg_worker_routing_keys_active",
            url_rk_idle
        )
        .is_none(),
        "removing a worker with no published routing-key gauge must not mint a zero gauge"
    );
    assert!(!is_interned(url_rk_idle));

    let url_rk_active = "http://plain-rk-active:8080";
    let rk_active = ready_worker(url_rk_active, "m");
    let rk_active_id = registry
        .register(Arc::clone(&rk_active))
        .expect("registered");
    let rk_guard = WorkerLoadGuard::with_key(Arc::clone(&rk_active), Some("key-active"));
    assert!(gauge_line(
        &handle.render(),
        "smg_worker_routing_keys_active",
        url_rk_active
    )
    .is_some_and(|l| l.ends_with(" 1")));
    registry.remove(&rk_active_id);
    let after_rk_remove = handle.render();
    let rk_line = gauge_line(
        &after_rk_remove,
        "smg_worker_routing_keys_active",
        url_rk_active,
    )
    .unwrap_or_else(|| panic!("missing routing-key gauge after removal:\n{after_rk_remove}"));
    assert!(
        rk_line.ends_with(" 0"),
        "removed worker routing-key gauge stayed stale on plain recorder: {rk_line}"
    );
    assert!(!is_interned(url_rk_active));

    // Further routing-key mutations on the retired worker neither write nor re-intern its URL.
    rk_active.increment_routing_key_load("key-retired");
    rk_active.decrement_routing_key_load("key-retired");
    assert!(!is_interned(url_rk_active));

    drop(rk_guard);
    assert_eq!(rk_active.routing_key_load(), 0);
    assert!(gauge_line(
        &handle.render(),
        "smg_worker_routing_keys_active",
        url_rk_active
    )
    .is_some_and(|l| l.ends_with(" 0")));
}
