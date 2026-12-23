use std::collections::HashMap;

use axum::{routing::get, Json, Router};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::ConnectionMode,
    load::state::TestFeed,
    model_card::ModelCard,
    test_support::{LoadReaders, RefusedAddress, WorkerMonitor, WorkerRegistry},
};
use tokio::{net::TcpListener, task::JoinSet};

use super::*;

fn monitor(registry: &Arc<WorkerRegistry>) -> Arc<WorkerMonitor> {
    let readers = Arc::new(LoadReaders::Aware);
    Arc::new(WorkerMonitor::new(
        Arc::clone(registry),
        readers,
        3600,
        false,
        false,
    ))
}

fn counting(worker: &Arc<dyn Worker>) -> Room {
    let mut room = room(vec![queued_and_sent(4.0)], 0);
    room.workers = [Arc::clone(worker)].into();
    room.ids.push(worker_id(worker.as_ref()));
    room
}

fn running_window_room(worker: &Arc<dyn Worker>) -> Room {
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::Load(LoadField::Running), 1.0)], 1.0, None)
    };
    let mut room = room(vec![rule], 0);
    room.workers = [Arc::clone(worker)].into();
    room.ids.push(worker_id(worker.as_ref()));
    room
}

#[tokio::test]
async fn a_restart_supersedes_the_previous_runs_report_in_a_standing_pool() {
    let registry = Arc::new(WorkerRegistry::new());
    let built = <BasicWorkerBuilder>::new("grpc://worker:8000")
        .model(ModelCard::new(MODEL))
        .connection_mode(ConnectionMode::Grpc)
        .label("max_running_requests", "64")
        .health_config(no_health_check())
        .build();
    let worker: Arc<dyn Worker> = Arc::new(built);
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = monitor(&registry);
    monitor.start_event_loop();
    let (_, at) = monitor.load_snapshot().report_for(&worker).expect("start");
    let push = || {
        let load = EngineLoad {
            waiting_requests: 7,
            max_running_requests: 256,
            ..EngineLoad::default()
        };
        monitor.apply_pushed_load(&worker, 0, &load, at);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };
    let busy = push();
    let room = counting(&worker);
    let windowed = running_window_room(&worker);
    room.staffed(&busy, at);
    windowed.staffed(&busy, at);
    assert_eq!(room.first(), (7.0, 4.0, 1));
    assert_eq!(windowed.first(), (0.0, 256.0, 1));
    monitor.stop().await;
    monitor.start_event_loop();
    let restart = monitor.load_snapshot();
    room.admitted.reported(&restart, &room.clock, at);
    windowed.admitted.reported(&restart, &windowed.clock, at);
    assert_eq!(room.first(), (0.0, 4.0, 1), "new run");
    assert_eq!(
        windowed.first(),
        (0.0, 64.0, 1),
        "restart clears retained window back to registration label"
    );
    room.staffed(&busy, at);
    assert_eq!(room.first(), (0.0, 4.0, 1), "old request snapshot");
    let after = push();
    room.admitted.reported(&after, &room.clock, at);
    windowed.admitted.reported(&after, &windowed.clock, at);
    assert_eq!(room.first(), (7.0, 4.0, 1), "same sample in the new run");
    assert_eq!(windowed.first(), (0.0, 256.0, 1), "new run complete report");
    room.admitted.reported(&restart, &room.clock, at);
    assert_eq!(room.first(), (7.0, 4.0, 1), "old start");
    monitor.stop().await;
}

#[tokio::test]
async fn an_answer_omitting_a_pinned_rank_withdraws_its_start_from_every_pool() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });
    let builder = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL));
    let worker: Arc<dyn Worker> = Arc::new(builder.dp_config(1, 2).build());
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = monitor(&registry);
    monitor.start_event_loop();
    let mut feed = monitor.subscribe();
    let start = monitor.load_snapshot();
    let (_, now) = start.report_for(&worker).expect("rank 1 starts idle");
    let room = counting(&worker);
    room.staffed(&start, now);
    assert_eq!(room.first(), (0.0, 4.0, 1));

    feed.changed().await.expect("rank 0 alone answered");
    let empty = feed.borrow().clone();
    assert!(empty.report_for(&worker).is_none());
    room.admitted.reported(&empty, &room.clock, now);
    assert_eq!(room.first(), (0.0, 0.0, 0), "withdrawn");
    room.admitted.reported(&start, &room.clock, now);
    assert_eq!(room.first(), (0.0, 0.0, 0), "old start delivered again");
    for (published, given) in [(&empty, &start), (&start, &empty)] {
        let joining = counting(&worker);
        joining.admitted.reported(published, &joining.clock, now);
        joining.staffed(given, now);
        assert_eq!(joining.first(), (0.0, 0.0, 0), "joining list");
    }
    let mut report = one_rank_load_reqs_only(2, 0.0, 0.0);
    report.loads[0].dp_rank = 1;
    report.sampled_at = Some(now);
    let rows = vec![(worker.url().to_owned(), report)];
    let later = LoadSnapshot::from_loads_with_sources_for_test(rows, |_| Some(Arc::clone(&worker)));
    room.admitted.reported(&later, &room.clock, now);
    room.admitted.reported(&empty, &room.clock, now);
    assert_eq!(room.first(), (2.0, 4.0, 1), "rank 1 answered since");
    monitor.stop().await;
}

#[tokio::test]
async fn a_ready_worker_starts_idle_and_counts() {
    let fields = [
        LoadField::Running,
        LoadField::RunningPrefillTokens,
        LoadField::Queued,
        LoadField::WaitingUncachedTokens,
        LoadField::KvUsage,
        LoadField::ActiveKv,
        LoadField::ResidentTokens,
    ];
    let mut terms = vec![(CostTerm::SentRequests, 1.0), (CostTerm::SentTokens, 1.0)];
    terms.extend(fields.map(|field| (CostTerm::Load(field), 1.0)));
    for ready_before_the_start in [true, false] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut room = room(vec![load_limit(&terms, 4.0, Some(&tally))], 0);
        let address = RefusedAddress::reserve();
        let worker = ready_worker(&address.http_url(), MODEL);
        room.workers = [Arc::clone(&worker)].into();
        room.ids.push(worker_id(worker.as_ref()));
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = monitor(&registry);
        let mut feed = monitor.subscribe();
        let loads = if ready_before_the_start {
            registry.register(Arc::clone(&worker)).expect("registered");
            monitor.start_event_loop();
            monitor.load_snapshot()
        } else {
            monitor.start_event_loop();
            registry.register(Arc::clone(&worker)).expect("registered");
            let joined = feed.wait_for(|loads| loads.report_for(&worker).is_some());
            joined.await.expect("the join").clone()
        };
        let case = format!("ready before the start: {ready_before_the_start}");
        let (_, start) = loads.report_for(&worker).expect(&case);

        room.staffed(&loads, start);
        assert_eq!(room.first(), (0.0, 4.0, 1), "counted idle, {case}");
        let judged = || judge(&room.load_limits, &request(-100));
        assert_eq!(judged(), Some(Judged::Passed), "{case}");
        monitor.stop().await;
    }

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let feed_terms = [
        (CostTerm::Load(LoadField::RunningPrefillTokens), 1.0),
        (CostTerm::SentTokens, 1.0),
    ];
    let mut room = room(vec![load_limit(&feed_terms, 4.0, Some(&tally))], 0);
    let worker = ready_worker("http://test-feed-start:8000", MODEL);
    room.workers = [Arc::clone(&worker)].into();
    room.ids.push(worker_id(worker.as_ref()));
    let mut rx = None;
    let feed = TestFeed::attached_to(|recv| rx = recv);
    feed.publish_with_starting(&HashMap::new(), &[worker.url()]);
    let loads = rx.expect("receiver").borrow().clone();
    let (_, start) = loads.report_for(&worker).expect("test feed start");
    room.staffed(&loads, start);
    assert_eq!(room.first(), (0.0, 4.0, 1), "TestFeed starting record");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
}

#[tokio::test]
async fn a_starting_record_releases_no_send() {
    let registry = Arc::new(WorkerRegistry::new());
    let address = RefusedAddress::reserve();
    let old = ready_worker(&address.http_url(), MODEL);
    let id = registry.register(Arc::clone(&old)).expect("registered");
    let monitor = monitor(&registry);
    monitor.start_event_loop();
    let mut feed = monitor.subscribe();
    let next: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::carrying(&old).priority(5).build());
    assert!(registry.replace(&id, Arc::clone(&next)));
    let started = feed.wait_for(|loads| loads.report_for(&next).is_some());
    let started = started.await.expect("the successor's start").clone();
    monitor.stop().await;
    assert_eq!(worker_id(old.as_ref()), worker_id(next.as_ref()), "one row");

    let (_, joined) = started.report_for(&next).expect("a starting record");
    let before = joined - Duration::from_millis(2);
    let sent = joined - Duration::from_millis(1);
    let later = joined + Duration::from_secs(1);
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(later);
    let engine = vec![(next.url().to_owned(), report)];
    let engine =
        LoadSnapshot::from_loads_with_sources_for_test(engine, |_| Some(Arc::clone(&next)));
    let terms = [(CostTerm::SentRequests, 1.0), (QUEUED, 1.0)];
    for untold in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut room = keeping(&terms, 1.0, &tally, 0);
        room.clock = DecisionClock::from_origin(before);
        room.ids.push(worker_id(old.as_ref()));
        room.workers = [Arc::clone(&old)].into();
        room.staffed(&room.loads(&[(0, 0)], before), before);
        if untold {
            room.send_untold(0, 1, sent);
        } else {
            room.send(&tally, 0, 1, sent);
        }
        room.workers = [Arc::clone(&next)].into();
        room.staffed(&started, joined);
        assert_eq!(room.first(), (1.0, 1.0, 1), "in flight, untold: {untold}");
        let judged = || judge(&room.load_limits, &request(-100));
        assert_eq!(judged(), Some(Judged::WouldHold), "untold: {untold}");
        room.admitted.reported(&engine, &room.clock, later);
        assert_eq!(room.first(), (0.0, 1.0, 1), "stated, untold: {untold}");
        assert_eq!(judged(), Some(Judged::Passed), "untold: {untold}");
    }
}
