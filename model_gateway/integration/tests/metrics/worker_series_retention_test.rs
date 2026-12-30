use std::sync::Arc;

use smg::{
    observability::metrics_server::start_metrics_server,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    server::connection_timeouts::ConnectionTimeouts,
};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    metrics::writers::{Metrics, WorkerHandles},
};

use crate::{common::test_app::scrape, metrics::recorder};

const URL: &str = "grpc://[fd00::1]:50051";

fn worker_lines(body: &str) -> Vec<&str> {
    let label = format!("worker=\"{URL}\"");
    body.lines().filter(|line| line.contains(&label)).collect()
}

fn has_family(lines: &[&str], prefix: &str) -> bool {
    lines.iter().any(|line| line.starts_with(prefix))
}

fn worker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Regular)
            .build(),
    )
}

#[tokio::test]
async fn removed_worker_series_leave_the_scrape() {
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
    let registry = WorkerRegistry::new();

    let worker_id = registry.register(worker()).expect("a fresh URL registers");
    Metrics::record_worker_cb_transition(URL, "closed", "open");
    Metrics::record_kv_event_apply(URL, 0.000_01);
    Metrics::record_kv_event_lag(URL, 0.25);

    let body = scrape(addr).await;
    let lines = worker_lines(&body);
    for prefix in [
        "smg_worker_health{",
        "smg_worker_http2{",
        "smg_worker_cb_state{",
        "smg_worker_cb_transitions_total{",
        "smg_kv_event_apply_seconds_bucket{",
        "smg_kv_event_lag_seconds_count{",
    ] {
        assert!(
            has_family(&lines, prefix),
            "{prefix} missing for the registered worker:\n{body}"
        );
    }
    assert_eq!(
        body.matches("# TYPE smg_worker_health ").count(),
        1,
        "one family header per metric name:\n{body}"
    );

    let removed = registry
        .remove(&worker_id)
        .expect("the registration is removed");
    // Writers of late writes hold the worker, as every path that can write for an address does; the
    // store keeps the address retired while any of them can.
    Metrics::set_worker_health(URL, true);
    Metrics::record_worker_cb_outcome(&WorkerHandles::new(URL), "failure");
    let body = scrape(addr).await;
    assert!(
        worker_lines(&body).is_empty(),
        "series of the removed worker still in the scrape:\n{body}"
    );
    drop(removed);

    registry
        .register(worker())
        .expect("the retired URL registers again");
    let body = scrape(addr).await;
    let lines = worker_lines(&body);
    assert!(
        has_family(&lines, "smg_worker_health{") && has_family(&lines, "smg_worker_cb_state{"),
        "series missing after re-registration:\n{body}"
    );
    assert!(
        lines
            .iter()
            .filter(|line| line.starts_with("smg_worker_cb_transitions_total{"))
            .all(|line| line.ends_with(" 0")),
        "the removed registration's counter came back:\n{body}"
    );
}
