//! Admission when pushes and polls report different ranks of one worker.

use std::sync::atomic::AtomicI32;

use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::ConnectionMode,
    load::monitor::poll_group_once_for_test,
    test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{WorkerGroupKey, WorkerType},
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{super::Held, *};
use crate::load::load_report::tests::{poll_steps, ranked_load};

const ADDRESS: &str = "http://worker:8000";

/// Rank 1 pushes one waiting request at `start`, before rank 0 starts.
fn pushing(url: &str, start: Instant) -> (Room, Arc<WorkerMonitor>) {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 100.0, None)], 0);
    room.workers = [ready_worker(url, MODEL)].into();
    let worker = &room.workers[0];
    room.ids.push(worker_id(worker.as_ref()));
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(worker))
        .expect("a free address");
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(registry, readers, 1, false, false));
    monitor.apply_pushed_load(worker, 1, &waiting(1), start);
    (room, monitor)
}

fn waiting(waiting_requests: u32) -> EngineLoad {
    EngineLoad {
        waiting_requests,
        ..EngineLoad::default()
    }
}

fn push(room: &Room, monitor: &Arc<WorkerMonitor>, queued: u32, at: Instant) {
    monitor.apply_pushed_load(&room.workers[0], 0, &waiting(queued), at);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();
    room.admitted.reported(&loads, &room.clock, at);
}

#[tokio::test]
async fn each_push_of_one_rank_restates_the_workers_part() {
    let start = Instant::now();
    let (room, monitor) = pushing(ADDRESS, start);
    monitor.flush_pushed_for_test();
    room.staffed(&monitor.load_snapshot(), start);
    for queued in 1..4 {
        let at = start + Duration::from_secs(u64::from(queued));
        push(&room, &monitor, queued, at);
        assert_eq!(room.first().0, f64::from(queued + 1), "push {queued}");
    }
}

#[tokio::test]
async fn a_report_is_stale_by_its_silent_rank_while_another_rank_pushes() {
    let start = Instant::now();
    let (room, monitor) = pushing(ADDRESS, start);
    push(&room, &monitor, 1, start);
    room.staffed(&monitor.load_snapshot(), start);
    assert_eq!(room.first(), (2.0, 100.0, 1));
    let stale = start + MAX_AGE + Duration::from_secs(1);
    push(&room, &monitor, 2, stale);
    assert_eq!(room.first(), (0.0, 0.0, 0), "rank 1 is past the bound");
}

fn snapshot(room: &Room, pushed: Instant, ranks: &[(i32, Option<Instant>)]) -> Arc<LoadSnapshot> {
    let url = room.workers[0].url().to_owned();
    LoadSnapshot::from_loads_for_test(vec![(url, ranked_load(pushed, ranks))])
}

#[test]
fn a_send_counts_until_the_oldest_rank_catches_up() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(CostTerm::SentRequests, 1.0)];
    let room = room(vec![load_limit(&terms, 100.0, Some(&tally))], 1);
    let start = Instant::now();
    room.staffed(&snapshot(&room, start, &[(1, Some(start)); 2]), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 300, sent);
    let pushed = sent + Duration::from_secs(1);
    for (quiet, expected) in [(Some(start), 1.0), (None, 0.0)] {
        let loads = snapshot(&room, pushed, &[(1, Some(pushed)), (1, quiet)]);
        room.admitted.reported(&loads, &room.clock, pushed);
        assert_eq!(room.first().0, expected, "rank 1 sampled at {quiet:?}");
    }
}

#[tokio::test]
async fn two_polls_that_carry_the_same_push_each_refresh_the_quiet_rank() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("the address"));
    let now = Instant::now();
    let depth = Arc::new(AtomicI32::new(3));
    let answer = move || {
        let queued = depth.fetch_add(4, Relaxed);
        async move { axum::Json(ranked_load(now, &[(0, None), (queued, None)])) }
    };
    let routes = axum::Router::new().route("/v1/loads", axum::routing::get(answer));
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let tick = now - Duration::from_secs(1);
    let (room, monitor) = pushing(&url, tick - MAX_AGE);
    push(&room, &monitor, 2, now);
    let loads = monitor.load_snapshot();
    room.staffed(&loads, now);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    let (_, pushed) = loads.report(&url).expect("rank 0 pushed");
    let mut totals = Vec::new();
    for _ in 0..2 {
        poll_group_once_for_test(&monitor, &group, MAX_AGE, tick).await;
        let polled = monitor.load_snapshot();
        let (report, at) = polled.report(&url).expect("the poll answered");
        assert_eq!(at, pushed);
        assert_eq!(report.loads[0].sampled_at, Some(pushed));
        room.admitted.reported(&polled, &room.clock, now);
        totals.push((room.first(), report.loads[1].sampled_at.is_some()));
    }
    assert_eq!(totals, [((5.0, 100.0, 1), true), ((9.0, 100.0, 1), true)]);
}

#[test]
fn a_poll_can_change_the_ranks_without_moving_either_instant() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 100.0, None)], 1);
    let pushed = Instant::now();
    let live = (2, Some(pushed));
    let missing = LoadSnapshot::from_loads_for_test(Vec::new());
    room.staffed(&snapshot(&room, pushed, &[live]), pushed);
    assert_eq!(room.first().0, 2.0);
    for (ranks, expected) in [
        (vec![live, (3, None)], 5.0),
        (vec![live, (7, Some(pushed + Duration::from_nanos(1)))], 9.0),
        (vec![live], 2.0),
    ] {
        room.admitted.reported(&missing, &room.clock, pushed);
        let loads = snapshot(&room, pushed, &ranks);
        room.admitted.reported(&loads, &room.clock, pushed);
        assert_eq!(room.first().0, expected, "ranks {ranks:?}");
    }
}

#[test]
fn admission_reads_each_change_at_the_last_push_instant_once() {
    use super::super::Update;

    let worker = ready_worker(ADDRESS, MODEL);
    let mut held = Held::of(&worker);
    let clock = DecisionClock::new();
    let pushed = Instant::now() + Duration::from_secs(1);
    let mut snapshot = None;
    for (step, (report, expected)) in poll_steps(pushed).enumerate() {
        if let Some(row) = report {
            snapshot = Some(LoadSnapshot::from_loads_for_test(vec![(
                worker.url().to_owned(),
                row,
            )]));
        }
        let new = held.read(Update::Publication, snapshot.as_deref(), &clock, &[]);
        assert_eq!(new, expected.is_some(), "publication {step}");
    }
}
