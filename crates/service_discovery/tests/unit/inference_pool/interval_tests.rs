use std::collections::HashMap;

use axum::{extract::Query, http::header, response::IntoResponse, routing::get, Router};
use tokio::{net::TcpListener, runtime::Handle};
use tracing_test::traced_test;

use super::*;
use crate::testing::TestHost;

async fn spawn_fake_pod_api() -> (Client, watch::Receiver<usize>, tokio::task::JoinHandle<()>) {
    let (hits_tx, hits_rx) = watch::channel(0usize);
    let hits_tx = Arc::new(hits_tx);

    let app = Router::new().route(
        "/api/v1/pods",
        get(move |Query(params): Query<HashMap<String, String>>| {
            let hits_tx = Arc::clone(&hits_tx);
            async move {
                if params.get("watch").is_some_and(|v| v == "true") {
                    std::future::pending::<()>().await;
                }
                hits_tx.send_modify(|n| *n += 1);
                (
                    [(header::CONTENT_TYPE, "application/json")],
                    r#"{"apiVersion":"v1","kind":"PodList","metadata":{"resourceVersion":"1"},"items":[]}"#,
                )
                    .into_response()
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = Handle::current().spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let uri = format!("http://{addr}").parse().expect("uri");
    let client = Client::try_from(kube::Config::new(uri)).expect("client");
    (client, hits_rx, server)
}

#[tokio::test]
#[traced_test]
async fn run_inference_pool_discovery_clamps_zero_check_interval_without_panicking() {
    let (client, mut hits_rx, server) = spawn_fake_pod_api().await;
    let (targets_tx, targets_rx) = watch::channel(Vec::new());
    let config = InferencePoolDiscoveryConfig {
        namespace: None,
        check_interval: Duration::ZERO,
    };

    let task = Handle::current().spawn(run_inference_pool_discovery(
        client,
        config,
        targets_rx,
        TestHost::without_a_queue(),
    ));

    time::timeout(Duration::from_secs(5), hits_rx.wait_for(|&n| n >= 1))
        .await
        .expect("watcher must list pods")
        .expect("hits channel open");
    drop(targets_tx);

    time::timeout(Duration::from_secs(5), task)
        .await
        .expect("discovery loop must stop cleanly when targets watch closes")
        .expect("Duration::ZERO check_interval must not panic");
    assert!(logs_contain("InferencePool Pod store synced"));
    server.abort();
}

#[tokio::test]
#[traced_test]
async fn run_inference_pool_discovery_clamps_duration_max_check_interval() {
    let (client, mut hits_rx, server) = spawn_fake_pod_api().await;
    let (targets_tx, targets_rx) = watch::channel(Vec::new());
    let config = InferencePoolDiscoveryConfig {
        namespace: None,
        check_interval: Duration::MAX,
    };

    let task = Handle::current().spawn(run_inference_pool_discovery(
        client,
        config,
        targets_rx,
        TestHost::without_a_queue(),
    ));

    time::timeout(Duration::from_secs(5), hits_rx.wait_for(|&n| n >= 1))
        .await
        .expect("watcher must list pods")
        .expect("hits channel open");
    drop(targets_tx);

    time::timeout(Duration::from_secs(5), task)
        .await
        .expect("discovery loop must stop cleanly when targets watch closes")
        .expect("Duration::MAX check_interval must not panic");
    assert!(logs_contain("check_interval_secs=31536000"));
    server.abort();
}

#[test]
fn clamp_check_interval_bounds_extremes_and_preserves_valid_values() {
    assert_eq!(clamp_check_interval(Duration::ZERO), MIN_CHECK_INTERVAL);
    assert_eq!(
        clamp_check_interval(Duration::from_nanos(1)),
        MIN_CHECK_INTERVAL
    );
    assert_eq!(clamp_check_interval(MIN_CHECK_INTERVAL), MIN_CHECK_INTERVAL);
    assert_eq!(
        clamp_check_interval(Duration::from_secs(60)),
        Duration::from_secs(60)
    );
    assert_eq!(clamp_check_interval(MAX_CHECK_INTERVAL), MAX_CHECK_INTERVAL);
    assert_eq!(
        clamp_check_interval(MAX_CHECK_INTERVAL + Duration::from_secs(1)),
        MAX_CHECK_INTERVAL
    );
    assert_eq!(clamp_check_interval(Duration::MAX), MAX_CHECK_INTERVAL);
}

#[tokio::test(start_paused = true)]
async fn clamped_intervals_tick_at_expected_bounds() {
    let mut min_interval = time::interval(clamp_check_interval(Duration::ZERO));
    min_interval.tick().await;
    let start = time::Instant::now();
    min_interval.tick().await;
    assert_eq!(start.elapsed(), MIN_CHECK_INTERVAL);

    let mut max_interval = time::interval(clamp_check_interval(Duration::MAX));
    max_interval.tick().await;
    let start = time::Instant::now();
    max_interval.tick().await;
    assert_eq!(start.elapsed(), MAX_CHECK_INTERVAL);
}
