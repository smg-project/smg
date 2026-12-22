//! Report-only workers stay dirty across a caught readiness panic in `Held::restate` without
//! leaking a zero deadline onto unrelated models sharing `Admitted::valid_through`.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicBool,
            Ordering::{Relaxed, SeqCst},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use axum::{routing::get, Json, Router};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    load::{
        monitor::poll_group_once_for_test,
        state::{one_rank_load_reqs_only, LoadSnapshot, LoadUpdate},
    },
    test_support::{panicking_readiness, ready_worker, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{
        LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerGroupKey,
        WorkerLoadResponse, WorkerType,
    },
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{
    expiring_queued_rule, load_limit, on_join_runtime_state, queued_and_sent, worker_id, Admitted,
    CostTerm, DecisionClock, Hold, IncrementalSink, LoadLimitRule, LoadLimits, QueuedSample, Role,
    WorkerId, WorkerVerdict, COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};

/// A queue depth without `held`, so this worker sets no deadline in `Admitted::valid_through`.
struct PlainQueuedSample(i32);

impl LoadRecord for PlainQueuedSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_reqs: self.0,
            ..Default::default()
        }
    }
    fn values_sent(&self) -> usize {
        0
    }
    fn engine_silence(&self) -> Option<Duration> {
        None
    }
    fn reports_every_step(&self) -> bool {
        false
    }
    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

fn overloaded(admitted: &Admitted, limits: &Arc<LoadLimits>, id: WorkerId) -> Option<bool> {
    admitted
        .verdicts(limits, None)
        .overloaded(Role::Single, (id, 0))
}

fn queued_snapshot(
    worker: &Arc<dyn Worker>,
    queued: i32,
    at: Instant,
    with_held: bool,
) -> Arc<LoadSnapshot> {
    let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
    report.sampled_at = Some(at);
    report.loads[0].sampled_at = Some(at);
    if with_held {
        report.loads[0].values.push(NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        });
    }
    LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), report)])
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn report_only_worker_revalidates_on_sweep_after_routing_state_panic_following_signal_expiry()
{
    let registry = Arc::new(WorkerRegistry::new());
    let panic_rs = Arc::new(AtomicBool::new(false));
    let worker = panicking_readiness(
        ready_worker("http://rp-expiry:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        None,
    );
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("report-only", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let lim = admitted.load_limits(0, MODEL).expect("admission");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    monitor.apply_pushed_load(&worker, 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert_eq!(overloaded(&admitted, &lim, id), Some(true));
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t0 + MAX_AGE));

    let t1 = t0 + MAX_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t1);
    assert_eq!(overloaded(&admitted, &lim, id), Some(true));
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(0), t2);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    panic_rs.store(true, SeqCst);
    let res = catch_unwind(AssertUnwindSafe(|| admitted.reported(&s1, &clock, t2)));
    assert!(res.is_err(), "routing_state panic must unwind to caller");
    assert_eq!(overloaded(&admitted, &lim, id), Some(true));
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

    panic_rs.store(false, SeqCst);
    let t3 = t2 + Duration::from_millis(500);
    admitted.swept(&clock, t3);
    assert_eq!(
        overloaded(&admitted, &lim, id),
        Some(false),
        "unchanged-health sweep must revalidate the stored report after a caught readiness panic"
    );
    let through = admitted.valid_through.load(Relaxed);
    assert!(
        through > clock.micros(t3) && through <= clock.micros(t2 + MAX_AGE),
        "sweep must publish the refreshed signal deadline: {through}"
    );

    let t4 = t2 + MAX_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t4);
    assert_eq!(overloaded(&admitted, &lim, id), Some(true));
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
}

#[derive(Clone, Copy, Debug)]
enum Recovery {
    Sweep,
    ReplayFullWalk,
    RepeatSample,
    ReplayIncremental,
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn report_only_worker_revalidates_on_sweep_and_replay_after_readiness_panic() {
    let recoveries = [
        Recovery::Sweep,
        Recovery::ReplayFullWalk,
        Recovery::RepeatSample,
        Recovery::ReplayIncremental,
    ];
    for panic_on_status in [false, true] {
        for recovery in recoveries {
            let panic_flag = Arc::new(AtomicBool::new(false));
            let base = ready_worker("http://rp-plain:8000", MODEL);
            let worker = if panic_on_status {
                panicking_readiness(base, None, Some(Arc::clone(&panic_flag)))
            } else {
                panicking_readiness(base, Some(Arc::clone(&panic_flag)), None)
            };
            let mut admitted = Admitted::new(1);
            let rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
            admitted.admit("report-only", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
            let lim = admitted.load_limits(0, MODEL).expect("admission");
            let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
            let id = worker_id(&*worker);
            let clock = DecisionClock::new();
            let t0 = Instant::now();
            let t1 = t0 + Duration::from_secs(1);
            let t2 = t1 + Duration::from_secs(1);
            let t3 = t2 + Duration::from_secs(1);

            let fresh = if matches!(recovery, Recovery::ReplayIncremental) {
                let registry = Arc::new(WorkerRegistry::new());
                assert!(registry.register(Arc::clone(&worker)).is_some());
                let monitor = Arc::new(WorkerMonitor::with_sink(
                    registry,
                    Arc::new(IncrementalSink),
                    60,
                    false,
                    false,
                ));
                monitor.apply_pushed_load(&worker, 0, &QueuedSample(10), t0);
                monitor.flush_pushed_for_test();
                let s0 = monitor.load_snapshot();
                admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
                admitted.reported(&s0, &clock, t0);
                monitor.apply_pushed_load(&worker, 0, &QueuedSample(0), t1);
                monitor.flush_pushed_for_test();
                monitor.load_snapshot()
            } else {
                let s0 = queued_snapshot(&worker, 10, t0, false);
                admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
                admitted.reported(&s0, &clock, t0);
                queued_snapshot(&worker, 0, t1, false)
            };
            assert_eq!(overloaded(&admitted, &lim, id), Some(true));
            assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

            panic_flag.store(true, SeqCst);
            let res = catch_unwind(AssertUnwindSafe(|| admitted.reported(&fresh, &clock, t1)));
            assert!(
                res.is_err(),
                "panic_on_status={panic_on_status} {recovery:?}"
            );
            assert_eq!(overloaded(&admitted, &lim, id), Some(true));
            assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

            panic_flag.store(false, SeqCst);
            match recovery {
                Recovery::Sweep => {
                    admitted.swept(&clock, t2);
                }
                Recovery::ReplayFullWalk | Recovery::ReplayIncremental => {
                    admitted.reported(&fresh, &clock, t2);
                    assert_eq!(
                        overloaded(&admitted, &lim, id),
                        Some(true),
                        "panic_on_status={panic_on_status} {recovery:?} must skip unchanged publication"
                    );
                    admitted.swept(&clock, t3);
                }
                Recovery::RepeatSample => {
                    let repeat = queued_snapshot(&worker, 0, t1, false);
                    admitted.reported(&repeat, &clock, t2);
                    assert_eq!(
                        overloaded(&admitted, &lim, id),
                        Some(true),
                        "panic_on_status={panic_on_status} {recovery:?} must skip repeat sample publication"
                    );
                    admitted.swept(&clock, t3);
                }
            }
            assert_eq!(
                overloaded(&admitted, &lim, id),
                Some(false),
                "panic_on_status={panic_on_status} {recovery:?} must revalidate verdict on sweep"
            );
            assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
        }
    }
}

#[test]
fn readiness_panic_does_not_leak_zero_valid_through_onto_unrelated_model() {
    let mut admitted = Admitted::new(2);
    let plain_rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
    let expiring_rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("model-a", (i32::MIN, -1), vec![plain_rule], COUNT_ONLY, [0]);
    admitted.admit(
        "model-b",
        (i32::MIN, -1),
        vec![expiring_rule],
        COUNT_ONLY,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("model-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("model-b");

    let panic_a = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://rp-model-a:8000", MODEL),
        Some(Arc::clone(&panic_a)),
        None,
    );
    let worker_b = ready_worker("http://rp-model-b:8000", "model-b");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_a = worker_id(&*worker_a);
    let id_b = worker_id(&*worker_b);
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let s0_a = queued_snapshot(&worker_a, 10, t0, false);
    let s0_b = queued_snapshot(&worker_b, 0, t0, true);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0_a), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0_b), &clock, t0);
    assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(true));
    assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(false));
    let deadline_b = admitted.valid_through.load(Relaxed);
    assert!(deadline_b > clock.micros(t0) && deadline_b <= clock.micros(t0 + MAX_AGE));

    let t1 = t0 + Duration::from_secs(1);
    let s1_a = queued_snapshot(&worker_a, 0, t1, false);
    panic_a.store(true, SeqCst);
    let res = catch_unwind(AssertUnwindSafe(|| admitted.reported(&s1_a, &clock, t1)));
    assert!(res.is_err());

    // Keep worker_a panicking while checking unrelated model-b refresh behavior.
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        deadline_b,
        "caught readiness panic must not zero Admitted::valid_through"
    );
    let t2 = t1 + Duration::from_secs(1);
    assert!(
        !admitted.refresh(&clock, t2),
        "refresh before model-b's deadline must stay on fast path"
    );

    let t3 = t0 + MAX_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t3);
    assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(true));
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
    assert!(!admitted.refresh(&clock, t3 + Duration::from_millis(1)));

    panic_a.store(false, SeqCst);
    admitted.swept(&clock, t3 + Duration::from_secs(1));
    assert_eq!(
        overloaded(&admitted, &lim_a, id_a),
        Some(false),
        "sweep must revalidate model-a once its readiness panic clears"
    );
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn persistent_readiness_panic_does_not_block_unrelated_worker_publications() {
    for (initial_a, saved_a, before_sweep, after_sweep) in [
        (10, 0, Some(true), Some(false)),
        (0, 10, Some(false), Some(true)),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let panic_a = Arc::new(AtomicBool::new(false));
        let worker_a = panicking_readiness(
            ready_worker("http://rp-persist-a:8000", MODEL),
            Some(Arc::clone(&panic_a)),
            None,
        );
        let worker_b = ready_worker("http://rp-persist-b:8000", "model-b");
        assert!(registry.register(Arc::clone(&worker_a)).is_some());
        assert!(registry.register(Arc::clone(&worker_b)).is_some());
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let mut admitted = Admitted::new(2);
        let plain_rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
        let expiring_rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit("model-a", (i32::MIN, -1), vec![plain_rule], COUNT_ONLY, [0]);
        admitted.admit(
            "model-b",
            (i32::MIN, -1),
            vec![expiring_rule],
            COUNT_ONLY,
            [1],
        );
        let lim_a = admitted.load_limits(0, MODEL).expect("model-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("model-b");
        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
        let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
        let id_a = worker_id(&*worker_a);
        let id_b = worker_id(&*worker_b);
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(initial_a), t0);
        monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(0), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();
        admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        assert_eq!(overloaded(&admitted, &lim_a, id_a), before_sweep);
        assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(false));
        assert_eq!(admitted.kept.lock().last_cursor, s0.cursor());
        let deadline_t0 = admitted.valid_through.load(Relaxed);
        assert!(deadline_t0 > clock.micros(t0) && deadline_t0 <= clock.micros(t0 + MAX_AGE));

        let t1 = t0 + Duration::from_secs(1);
        monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(saved_a), t1);
        monitor.flush_pushed_for_test();
        let s1 = monitor.load_snapshot();
        panic_a.store(true, SeqCst);
        let res = catch_unwind(AssertUnwindSafe(|| admitted.reported(&s1, &clock, t1)));
        assert!(res.is_err(), "worker_a readiness panic must unwind");
        assert_eq!(overloaded(&admitted, &lim_a, id_a), before_sweep);
        assert_eq!(admitted.kept.lock().last_cursor, s0.cursor());

        // Keep worker_a armed while worker_b crosses its overload limit.
        let t2 = t1 + Duration::from_secs(1);
        monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(10), t2);
        monitor.flush_pushed_for_test();
        let s2 = monitor.load_snapshot();
        let replayed: Vec<&str> = s2
            .changed_since(s0.cursor())
            .expect("incremental replay window must stay in range")
            .collect();
        assert_eq!(replayed, vec![worker_a.url(), worker_b.url()]);

        admitted.reported(&s2, &clock, t2);
        assert_eq!(
            overloaded(&admitted, &lim_b, id_b),
            Some(true),
            "incremental publication must apply worker_b crossing overload while worker_a stays armed"
        );
        assert_eq!(
            admitted.kept.lock().last_cursor,
            s2.cursor(),
            "incremental publication must advance last_cursor past the skipped dirty worker"
        );
        let deadline_t2 = admitted.valid_through.load(Relaxed);
        assert!(
            deadline_t2 > deadline_t0 && deadline_t2 <= clock.micros(t2 + MAX_AGE),
            "incremental publication must publish worker_b's refreshed deadline: {deadline_t2}"
        );
        assert_eq!(overloaded(&admitted, &lim_a, id_a), before_sweep);

        // Also verify incremental recovery and full-walk publication while worker_a stays armed.
        let t3 = t2 + Duration::from_secs(1);
        monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(0), t3);
        monitor.flush_pushed_for_test();
        let s3 = monitor.load_snapshot();
        admitted.reported(&s3, &clock, t3);
        assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(false));
        assert_eq!(admitted.kept.lock().last_cursor, s3.cursor());
        let deadline_t3 = admitted.valid_through.load(Relaxed);
        assert!(deadline_t3 > deadline_t2 && deadline_t3 <= clock.micros(t3 + MAX_AGE));

        let t4 = t3 + Duration::from_secs(1);
        let s4 = queued_snapshot(&worker_b, 10, t4, true);
        admitted.reported(&s4, &clock, t4);
        assert_eq!(
            overloaded(&admitted, &lim_b, id_b),
            Some(true),
            "full-walk publication must apply worker_b while worker_a stays armed"
        );
        let deadline_t4 = admitted.valid_through.load(Relaxed);
        assert!(deadline_t4 > deadline_t3 && deadline_t4 <= clock.micros(t4 + MAX_AGE));

        panic_a.store(false, SeqCst);
        let t5 = t4 + Duration::from_secs(1);
        admitted.swept(&clock, t5);
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            after_sweep,
            "initial_a={initial_a} saved_a={saved_a}: next sweep must apply worker_a's saved report once its readiness panic clears"
        );
        assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(true));
    }
}

struct WithdrawnFixture {
    worker: Arc<dyn Worker>,
    panic_rs: Arc<AtomicBool>,
    panic_st: Arc<AtomicBool>,
    s0: Arc<LoadSnapshot>,
    s1: Arc<LoadSnapshot>,
}

async fn withdrawn_worker_snapshots() -> WithdrawnFixture {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let serve_empty = Arc::new(AtomicBool::new(false));
    let serve_empty_route = Arc::clone(&serve_empty);
    let routes = Router::new().route(
        "/v1/loads",
        get(move || {
            let empty = serve_empty_route.load(SeqCst);
            async move {
                if empty {
                    Json(WorkerLoadResponse::default())
                } else {
                    Json(one_rank_load_reqs_only(10, 0.0, 0.0))
                }
            }
        }),
    );
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker = panicking_readiness(
        ready_worker(&url, MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();
    poll_group_once_for_test(&monitor, &group, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    assert!(
        s0.report_for(&worker)
            .is_some_and(|(r, _)| r.total_waiting_reqs() == 10),
        "first explicit poll must publish the initial overloaded snapshot"
    );

    serve_empty.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(
        matches!(s1.update_for(&worker), Some(LoadUpdate::Withdrawn(_))),
        "second explicit poll must publish the withdrawal snapshot"
    );
    server.abort_all();

    let replayed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("withdrawal must stay in incremental replay window")
        .collect();
    assert_eq!(replayed, vec![worker.url()]);

    WithdrawnFixture {
        worker,
        panic_rs,
        panic_st,
        s0,
        s1,
    }
}

#[tokio::test]
async fn withdrawn_report_followed_by_readiness_panic_clears_veto_on_replay() {
    let fixture = withdrawn_worker_snapshots().await;

    for panic_flag in [&fixture.panic_rs, &fixture.panic_st] {
        let mut admitted = Admitted::new(1);
        let rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
        admitted.admit("report-only", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let lim_a = admitted.load_limits(0, MODEL).expect("admission");
        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fixture.worker)]);
        let id_a = worker_id(&*fixture.worker);
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t1 + Duration::from_secs(1);
        let t3 = t2 + Duration::from_secs(1);

        admitted.staffed(
            &lim_a,
            0,
            (&list_a, &[id_a], None),
            Some(&fixture.s0),
            &clock,
            t0,
        );
        admitted.reported(&fixture.s0, &clock, t0);
        assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(true));
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
        assert_eq!(admitted.kept.lock().last_cursor, fixture.s0.cursor());

        panic_flag.store(true, SeqCst);
        let res = catch_unwind(AssertUnwindSafe(|| {
            admitted.reported(&fixture.s1, &clock, t1);
        }));
        assert!(res.is_err(), "readiness panic after withdrawal must unwind");
        assert_eq!(admitted.kept.lock().last_cursor, fixture.s0.cursor());
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
        let veto_after_panic = overloaded(&admitted, &lim_a, id_a);

        panic_flag.store(false, SeqCst);
        admitted.reported(&fixture.s1, &clock, t2);
        assert_eq!(
            admitted.kept.lock().last_cursor,
            fixture.s1.cursor(),
            "replay must advance last_cursor"
        );
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            Some(false),
            "replay after withdrawal and readiness panic must clear obsolete report veto without waiting for a sweep"
        );
        assert_eq!(
            veto_after_panic,
            Some(false),
            "withdrawal must mask report-dependent veto before readiness read panics"
        );
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        let s2 = queued_snapshot(&fixture.worker, 10, t3, false);
        admitted.reported(&s2, &clock, t3);
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            Some(true),
            "subsequent overloaded report must clear UNREPORTED and restore overload veto"
        );
    }
}

#[tokio::test]
async fn withdrawn_report_followed_by_readiness_panic_clears_veto_and_closes_queue() {
    let fixture = withdrawn_worker_snapshots().await;

    for panic_flag in [&fixture.panic_rs, &fixture.panic_st] {
        let mut admitted = Admitted::new(1);
        let veto = load_limit(&[(QUEUED, 1.0)], 5.0, None);
        let queue = LoadLimitRule {
            index: 1,
            ..queued_and_sent(20.0)
        };
        admitted.admit(
            "veto-and-queue",
            (i32::MIN, -1),
            vec![veto, queue],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let lim_a = admitted.load_limits(0, MODEL).expect("admission");
        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fixture.worker)]);
        let id_a = worker_id(&*fixture.worker);
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t1 + Duration::from_secs(1);
        let t3 = t2 + Duration::from_secs(1);
        let t4 = t3 + Duration::from_secs(1);

        admitted.staffed(
            &lim_a,
            0,
            (&list_a, &[id_a], None),
            Some(&fixture.s0),
            &clock,
            t0,
        );
        admitted.reported(&fixture.s0, &clock, t0);
        assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(true));
        assert!(lim_a.open(), "10 queued < 20 queue limit leaves gate open");
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 1);
        assert_eq!(lim_a.counted[0].load(SeqCst), 1);
        assert_eq!(lim_a.counted[1].load(SeqCst), 1);

        panic_flag.store(true, SeqCst);
        let res = catch_unwind(AssertUnwindSafe(|| {
            admitted.reported(&fixture.s1, &clock, t1);
        }));
        assert!(res.is_err(), "readiness panic after withdrawal must unwind");
        assert_eq!(admitted.kept.lock().last_cursor, fixture.s0.cursor());
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            Some(false),
            "withdrawal must clear report veto before readiness read panics"
        );
        assert!(
            !lim_a.open(),
            "withdrawal must close queue latch before readiness read panics"
        );
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[1].load(SeqCst), 0);

        admitted.reported(&fixture.s1, &clock, t2);
        assert_eq!(
            admitted.kept.lock().last_cursor,
            fixture.s1.cursor(),
            "replay must advance last_cursor"
        );
        assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(false));
        assert!(
            !lim_a.open(),
            "replay after withdrawal and readiness panic must keep queue closed"
        );
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[1].load(SeqCst), 0);

        panic_flag.store(false, SeqCst);
        admitted.swept(&clock, t3);
        assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(false));
        assert!(!lim_a.open());
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[1].load(SeqCst), 0);

        let s2 = queued_snapshot(&fixture.worker, 10, t4, false);
        admitted.reported(&s2, &clock, t4);
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            Some(true),
            "subsequent overloaded report must restore veto"
        );
        assert!(
            lim_a.open(),
            "subsequent report under queue limit must reopen queue"
        );
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 1);
        assert_eq!(lim_a.counted[0].load(SeqCst), 1);
        assert_eq!(lim_a.counted[1].load(SeqCst), 1);
    }
}

#[test]
fn interrupted_join_does_not_contribute_free_capacity_on_full_publication() {
    for pre_existing_a in [false, true] {
        let mut admitted = Admitted::new(2);
        admitted.admit(
            "in-flight",
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "other",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [1],
        );
        let lim_if = admitted.load_limits(0, MODEL).expect("in-flight");
        let lim_other = admitted.load_limits(1, "model-b").expect("other");
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        let worker_a = ready_worker("http://join-unwind-a:8000", MODEL);
        let worker_b = ready_worker("http://join-unwind-b:8000", MODEL);
        let worker_c = ready_worker("http://join-unwind-c:8000", "model-b");
        let id_a = worker_id(&*worker_a);
        let id_b = worker_id(&*worker_b);
        let id_c = worker_id(&*worker_c);

        let list_other: Arc<[Arc<dyn Worker>]> = if pre_existing_a {
            Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_c)])
        } else {
            Arc::from([Arc::clone(&worker_c)])
        };
        let ids_other: Vec<WorkerId> = if pre_existing_a {
            vec![id_a, id_c]
        } else {
            vec![id_c]
        };
        let s0_c = queued_snapshot(&worker_c, 0, t0, false);
        admitted.staffed(
            &lim_other,
            0,
            (&list_other, &ids_other, None),
            Some(&s0_c),
            &clock,
            t0,
        );
        assert_eq!(lim_if.pools[0].free[0].load(Relaxed), 0);

        let list_ab: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]);
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_join_runtime_state(|worker| {
                assert_ne!(
                    worker.url(),
                    "http://join-unwind-b:8000",
                    "simulated runtime_state panic on B"
                );
            });
            admitted.staffed(
                &lim_if,
                0,
                (&list_ab, &[id_a, id_b], None),
                None,
                &clock,
                t0,
            );
        }));
        assert!(res.is_err(), "worker_b runtime_state panic must unwind");
        assert_eq!(lim_if.pools[0].free[0].load(Relaxed), 0);
        assert!(admitted.member_of(&lim_if, 0, (id_a, 0)).is_none());

        let t1 = t0 + Duration::from_secs(1);
        let unrelated = queued_snapshot(&worker_c, 1, t1, false);
        admitted.reported(&unrelated, &clock, t1);
        assert_eq!(
            lim_if.pools[0].free[0].load(Relaxed),
            0,
            "pre_existing_a={pre_existing_a}: full publication must not count uncommitted worker_a as free capacity"
        );
        assert!(
            !admitted
                .kept
                .lock()
                .workers
                .get(&(id_a, 0))
                .expect("worker_a")
                .needs_restate,
            "pre_existing_a={pre_existing_a}: interrupted join must not mark worker_a needs_restate"
        );
        assert!(
            admitted.member_of(&lim_if, 0, (id_a, 0)).is_none(),
            "worker_a remains absent from the sender table"
        );

        let t2 = t1 + Duration::from_secs(1);
        admitted.swept(&clock, t2);
        assert_eq!(lim_if.pools[0].free[0].load(Relaxed), 0);
        assert!(admitted.member_of(&lim_if, 0, (id_a, 0)).is_none());
    }
}
