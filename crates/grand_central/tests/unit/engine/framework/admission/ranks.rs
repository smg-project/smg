//! The cases of a worker of two ranks whose records the worker crate's own
//! monitor sums into one report: one rank pushes on, the other fell silent.

use smg_worker::{
    common_proto::EngineLoad,
    test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
};

use super::*;

/// A room of one worker under one load limit over the queue, with the
/// worker crate's own monitor over that worker. The silent rank pushed
/// one waiting request at `start`.
fn pushing(start: Instant) -> (Room, Arc<WorkerMonitor>) {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 100.0, None)], 1);
    let registry = Arc::new(WorkerRegistry::new());
    let worker = Arc::clone(&room.workers[0]);
    registry.register(worker).expect("a free address");
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(registry, readers, 1, false, false));
    monitor.apply_pushed_load(&room.workers[0], 1, &waiting(1), start);
    (room, monitor)
}

/// A record of `waiting_requests` waiting requests.
fn waiting(waiting_requests: u32) -> EngineLoad {
    EngineLoad {
        waiting_requests,
        ..EngineLoad::default()
    }
}

/// Rank 0 pushes `queued` waiting requests at `at`: the monitor publishes
/// its report and the admission is told it.
fn push(room: &Room, monitor: &Arc<WorkerMonitor>, queued: u32, at: Instant) {
    monitor.apply_pushed_load(&room.workers[0], 0, &waiting(queued), at);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();
    room.admitted.reported(&loads, &room.clock, at);
}

/// The report's own instant, the last record's, tells each push as new.
#[tokio::test]
async fn each_push_of_one_rank_restates_the_workers_part() {
    let start = Instant::now();
    let (room, monitor) = pushing(start);
    monitor.flush_pushed_for_test();
    room.staffed(&monitor.load_snapshot(), start);
    for queued in 1..4 {
        let at = start + Duration::from_secs(u64::from(queued));
        push(&room, &monitor, queued, at);
        assert_eq!(room.first().0, f64::from(queued + 1), "push {queued}");
    }
}

/// Past the age bound the report leaves the sums though rank 0 just pushed.
#[tokio::test]
async fn a_report_is_stale_by_its_silent_rank_while_another_rank_pushes() {
    let start = Instant::now();
    let (room, monitor) = pushing(start);
    push(&room, &monitor, 1, start);
    room.staffed(&monitor.load_snapshot(), start);
    assert_eq!(room.first(), (2.0, 100.0, 1));
    let stale = start + MAX_AGE + Duration::from_secs(1);
    push(&room, &monitor, 2, stale);
    assert_eq!(room.first(), (0.0, 0.0, 0), "rank 1 is past the bound");
}
