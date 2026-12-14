//! A worker that joins starts idle in the snapshot.

use super::*;
use crate::test_support::RefusedAddress;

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

/// A start and a rebuild from the registry leave each `Ready` worker a
/// sample: a starting record kept as it was, else one started there. A
/// stop leaves none.
#[tokio::test]
async fn each_ready_worker_holds_a_sample_after_a_start_or_a_rebuild() {
    let (registry, monitor) = build_monitor();
    let addresses = [(); 3].map(|()| RefusedAddress::reserve());
    let [early, reported, pending] = [0, 1, 2].map(|at| {
        let worker = ready_worker(&addresses[at].http_url(), "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        worker
    });
    pending.set_status(WorkerStatus::Pending);
    monitor.start_event_loop();
    let sample = |worker: &Arc<dyn Worker>| {
        let snapshot = monitor.load_snapshot();
        let sample = snapshot.sample_for(worker);
        sample.map(|sample| (sample.starting, sample.sampled_at, sample.publication))
    };
    let started = sample(&early).expect("started at the start");
    assert!(started.0 && sample(&reported).is_some_and(|(starting, ..)| starting));
    assert_eq!(sample(&pending), None);

    let _ = monitor.load_state.publish_group(
        &[],
        vec![(Arc::clone(&reported), Arc::new(answer_of(0, 7)))],
    );
    let report = sample(&reported).expect("its report");
    monitor.reconcile_from_registry();
    assert_eq!(sample(&early), Some(started), "kept as it was");
    let restarted = sample(&reported).expect("started at the rebuild");
    assert!(restarted.0 && restarted.2 < report.2, "behind its report");
    assert_eq!(sample(&pending), None);

    monitor.stop().await;
    assert_eq!((sample(&early), sample(&reported)), (None, None));
}
