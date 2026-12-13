//! A worker that joins starts idle in the snapshot.

use super::*;

/// The starting record stands, for admission alone, by the time the
/// engine of the worker that joined is asked.
#[tokio::test]
async fn a_worker_that_joins_starts_idle_until_its_engine_answers() {
    let (registry, monitor) = build_monitor();
    monitor.start_event_loop();
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker = ready_worker(&format!("http://{}", silent.local_addr().unwrap()), "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let _asked = silent.accept().await.unwrap();
    let snapshot = monitor.load_snapshot();
    let (idle, _) = snapshot.report_for(&worker).expect("the starting record");
    assert_eq!(
        (idle.total_running_reqs(), idle.total_waiting_reqs()),
        (0, 0)
    );
    assert!(snapshot.report_or_kept(worker.url()).is_none());
}
