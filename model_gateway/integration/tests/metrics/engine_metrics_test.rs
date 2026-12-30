use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
use smg::{
    observability::metrics_server::start_metrics_server,
    routers::grpc::backend_client::BasicWorkerBuilder,
    server::connection_timeouts::ConnectionTimeouts,
};
use smg_worker::metrics::writers::Metrics;

use crate::metrics::recorder;

const WORKER: &str = "grpc://prefill-0:30000";

#[tokio::test]
async fn engine_pd_gauge_appears_on_metrics_endpoint() {
    let handle = recorder();
    let (addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    let response = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 5,
            disagg_mode: Some("prefill".to_string()),
            kv_transfer_latency_ms: Some(2.5),
            kv_transfer_speed_gb_s: Some(8.0),
            prefill_queue_reqs: Some(6),
            decode_queue_reqs: Some(2),
            ..Default::default()
        }],
        ..Default::default()
    };
    let worker = BasicWorkerBuilder::new(WORKER).build();
    Metrics::record_engine_load(&worker, "test-model", "null", &response);

    let body = smg::server::http_client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .expect("metrics endpoint reachable")
        .text()
        .await
        .expect("metrics body");

    let worker = format!("worker=\"{WORKER}\"");
    let pd_latency_line = body
        .lines()
        .find(|l| l.starts_with("smg_engine_pd_kv_transfer_latency_ms{") && l.contains(&worker))
        .unwrap_or_else(|| panic!("PD KV transfer latency sample missing from /metrics:\n{body}"));
    assert!(
        pd_latency_line.contains("role=\"prefill\"") && pd_latency_line.contains("dp_rank=\"0\""),
        "PD latency sample missing role/dp_rank labels: {pd_latency_line}"
    );
    assert!(
        body.lines()
            .any(|l| l.starts_with("smg_engine_running_requests{") && l.contains(&worker)),
        "core engine sample missing from /metrics:\n{body}"
    );
    assert!(
        !body.contains("smg_allocator_"),
        "an rlib consumer that did not register jemalloc exposed allocator gauges:\n{body}"
    );
}
