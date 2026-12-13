//! A worker that joins is counted by its starting record until it is stale.

use smg_worker::test_support::{LoadReaders, WorkerMonitor, WorkerRegistry};
use tokio::net::TcpListener;

use super::*;

#[tokio::test]
async fn a_joined_worker_starts_idle_and_counts_until_that_record_is_stale() {
    let silent = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", silent.local_addr().expect("the address"));
    let fields = [
        LoadField::Running,
        LoadField::Queued,
        LoadField::WaitingUncachedTokens,
        LoadField::KvUsage,
        LoadField::ActiveKv,
        LoadField::ResidentTokens,
    ];
    let mut terms = vec![(CostTerm::SentRequests, 1.0)];
    terms.extend(fields.map(|field| (CostTerm::Load(field), 1.0)));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut room = room(vec![load_limit(&terms, 4.0, Some(&tally))], 0);
    room.workers = [ready_worker(&url, MODEL)].into();
    room.ids.push(worker_id(room.workers[0].as_ref()));
    let registry = Arc::new(WorkerRegistry::new());
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        readers,
        3600,
        false,
        false,
    ));
    monitor.start_event_loop();
    let start = Instant::now();
    registry
        .register(Arc::clone(&room.workers[0]))
        .expect("a free address");
    // The engine is asked behind the starting record and never answers.
    let _asked = silent.accept().await.expect("the join's ask");

    room.staffed(&monitor.load_snapshot(), start);
    assert_eq!(room.first(), (0.0, 4.0, 1), "counted idle");
    let judged = || judge(&room.load_limits, &request(-100));
    assert_eq!(judged(), Some(Judged::Passed));
    let stale = start + MAX_AGE + Duration::from_secs(1);
    room.admitted.swept(&room.clock, stale);
    assert_eq!(room.first(), (0.0, 0.0, 0), "a stale record counts nobody");
    assert_eq!(judged(), Some(Judged::WouldHold));
}
