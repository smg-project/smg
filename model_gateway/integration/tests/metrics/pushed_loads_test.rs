use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{RuntimeType, WorkerType},
};
use smg::{
    config::RouterConfig, observability::metrics_server::start_metrics_server,
    policies::kv_index::event_monitor::KvEventMonitor,
    server::connection_timeouts::ConnectionTimeouts,
};
use smg_worker::{identity::basic::Worker, kv_events::SubscriptionKind, worker::LoadReportSource};

use crate::{
    common::grpc_harness::{grpc_test_context, grpc_worker, serve_mock_worker_with},
    metrics::recorder,
};

const MODEL: &str = "mock-model";
const WORKERS: usize = 8;

async fn start_realistic_worker() -> u16 {
    serve_mock_worker_with(|port| mock_worker::config::Config {
        host: "127.0.0.1".to_string(),
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        model_id: MODEL.to_string(),
        tokenizer_path: MODEL.to_string(),
        realistic: true,
        engine: mock_worker::engine::EngineParams {
            prefix_cache: true,
            ..mock_worker::engine::EngineParams::default()
        },
        loads_like: mock_worker::engine::LoadsLike::Vllm,
        ..mock_worker::config::Config::default()
    })
    .await
}

fn has_load_only_batch(body: &str, url: &str) -> bool {
    let worker = format!("worker=\"{url}\"");
    body.lines()
        .filter(|line| {
            line.starts_with("smg_kv_event_batches_total{")
                && line.contains(&worker)
                && line.contains("disposition=\"load_only\"")
        })
        .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
        .sum::<f64>()
        >= 1.0
}

#[tokio::test]
async fn eight_workers_loads_reach_the_gateway_through_the_event_streams() {
    let handle = recorder();
    let (metrics_addr, _metrics_server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    let mut ports = Vec::with_capacity(WORKERS);
    for _ in 0..WORKERS {
        ports.push(start_realistic_worker().await);
    }

    // grpc_test_context starts the monitor's event loop, which can poll each worker as it
    // registers and fill its gauge; the 3600s interval holds off later polls.
    let config = RouterConfig::builder()
        .grpc_connection()
        .cache_aware_policy(0.5, 32, 1.1, 60, 1_000_000)
        .load_monitor_interval_secs(3600)
        .host("127.0.0.1")
        .port(0)
        .build_unchecked();
    let app_context = grpc_test_context(config, MODEL).await;
    let worker_monitor = app_context
        .worker_monitor
        .clone()
        .expect("the test context builds a worker monitor");
    let kv_monitor = Arc::new(KvEventMonitor::new());
    kv_monitor.set_load_sink(&worker_monitor);

    let mut urls = Vec::with_capacity(WORKERS);
    for port in &ports {
        let url = format!("grpc://127.0.0.1:{port}");
        let worker: Arc<dyn Worker> = Arc::new(
            grpc_worker(
                *port,
                WorkerType::Regular,
                RuntimeType::TokenSpeed,
                ModelCard::new(MODEL),
            )
            .build(),
        );
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        app_context
            .worker_registry
            .register(Arc::clone(&worker))
            .unwrap();
        kv_monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        urls.push(url);
    }

    let client = smg::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("test client");
    let deadline = Instant::now() + Duration::from_secs(15);
    let body = loop {
        let snapshot = worker_monitor.load_snapshot();
        let body = client
            .get(format!("http://{metrics_addr}/metrics"))
            .send()
            .await
            .expect("metrics endpoint reachable")
            .text()
            .await
            .expect("metrics body");
        let missing_gauges: Vec<&str> = urls
            .iter()
            .filter(|url| {
                let worker = format!("worker=\"{url}\"");
                !body.lines().any(|line| {
                    line.starts_with("smg_engine_running_requests{") && line.contains(&worker)
                })
            })
            .map(String::as_str)
            .collect();
        // Require a load_only batch and an Events-sourced snapshot per worker so
        // the registration poll cannot satisfy the check for an unpushed worker.
        let missing_load_only: Vec<&str> = urls
            .iter()
            .filter(|url| !has_load_only_batch(&body, url))
            .map(String::as_str)
            .collect();
        let missing_event_source: Vec<(&str, Option<LoadReportSource>)> = urls
            .iter()
            .filter_map(|url| {
                let source = snapshot.get(url).map(|report| report.source);
                (source != Some(LoadReportSource::Events)).then_some((url.as_str(), source))
            })
            .collect();
        if missing_gauges.is_empty()
            && missing_load_only.is_empty()
            && missing_event_source.is_empty()
        {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "missing smg_engine_running_requests for {missing_gauges:?}, \
             load_only batches for {missing_load_only:?}, \
             Events load source for {missing_event_source:?}:\n{body}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    for url in &urls {
        let usage = body
            .lines()
            .find(|line| {
                line.starts_with("smg_engine_token_usage{")
                    && line.contains(&format!("worker=\"{url}\""))
            })
            .unwrap_or_else(|| panic!("token usage gauge for {url} missing:\n{body}"));
        let value: f64 = usage.rsplit(' ').next().unwrap().parse().unwrap();
        assert!((0.0..=1.0).contains(&value), "{usage}");
    }
    kv_monitor.stop().await;
}
