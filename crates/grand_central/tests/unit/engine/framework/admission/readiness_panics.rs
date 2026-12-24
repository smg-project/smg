//! Report-only workers stay dirty across a caught readiness panic in `Held::restate` without
//! leaking a zero deadline onto unrelated models sharing `Admitted::valid_through`.

use std::{
    cell::Cell,
    future::Future,
    num::NonZeroU32,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
    sync::{
        atomic::{
            AtomicBool, AtomicU8, AtomicUsize,
            Ordering::{Relaxed, SeqCst},
        },
        mpsc, Arc, Mutex,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

use axum::{routing::get, Json, Router};
use serde_json::json;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerLoadGuard},
    load::{
        monitor::poll_group_once_for_test,
        state::{one_rank_load_reqs_only, LoadSnapshot, LoadUpdate},
    },
    test_support::{
        panicking_readiness, panicking_reads, ready_worker, without_runtime_state, LoadReaders,
        WorkerMonitor, WorkerRegistry, PANIC_METADATA, PANIC_URL,
    },
    worker::{
        LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerGroupKey,
        WorkerLoadResponse, WorkerType,
    },
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{
    expiring_queued_rule, index::on_rebind_step, interleaved, load_limit,
    load_panics::on_worker_load, look, on_forget_step, on_join_runtime_state, on_takes_step,
    queued_and_sent, rebind_scans, worker_id, Admitted, BandEntries, CostTerm, DecisionClock,
    DispatchCredit, Hold, IncrementalSink, LoadLimitRule, LoadLimits, Part, QueuedSample, Role,
    SentSettings, WorkerId, WorkerVerdict, COUNT_ONLY, FIRST, MAX_AGE, MODEL, QUEUED,
    SHARE_ISOLATED, UNREPORTED,
};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec, QueueOrder},
    engine::{
        decision::{ShedReason, Target, Targets},
        decision_engine::{Request, RequestMaker},
        framework::{
            admission::{
                at_the_in_flight_read, at_the_unobservable_recheck,
                booked::{Key as BookedKey, Under},
                BandTerms, DeferredDrops, RequestTerms,
            },
            Picker, TieBand,
        },
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        view::{Candidate, Constraints, RequestFacts},
        DecisionEngine, DecisionRefused, PlaceRequest, Prompt, Ticket, Turn, Unplaced,
    },
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
    tracking::{
        lease::{Lease, ReleaseReason, Side},
        Placed, Placement, RequestEnd,
    },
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
    assert_eq!(
        admitted.reported(&s1, &clock, t2),
        1,
        "routing_state panic must be isolated as an upkeep fault"
    );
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
            assert_eq!(
                admitted.reported(&fresh, &clock, t1),
                1,
                "panic_on_status={panic_on_status} {recovery:?}"
            );
            assert_eq!(overloaded(&admitted, &lim, id), Some(true));
            assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

            panic_flag.store(false, SeqCst);
            match recovery {
                Recovery::Sweep => {
                    assert_eq!(admitted.swept(&clock, t2).1, 0);
                }
                Recovery::ReplayFullWalk | Recovery::ReplayIncremental => {
                    assert_eq!(admitted.reported(&fresh, &clock, t2), 0);
                    assert_eq!(
                        overloaded(&admitted, &lim, id),
                        Some(false),
                        "panic_on_status={panic_on_status} {recovery:?} must revalidate pending retry on publication"
                    );
                    assert_eq!(admitted.swept(&clock, t3).1, 0);
                }
                Recovery::RepeatSample => {
                    let repeat = queued_snapshot(&worker, 0, t1, false);
                    assert_eq!(admitted.reported(&repeat, &clock, t2), 0);
                    assert_eq!(
                        overloaded(&admitted, &lim, id),
                        Some(false),
                        "panic_on_status={panic_on_status} {recovery:?} must revalidate pending retry on repeat sample"
                    );
                    assert_eq!(admitted.swept(&clock, t3).1, 0);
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
    assert_eq!(admitted.reported(&s1_a, &clock, t1), 1);

    // Keep worker_a panicking while checking unrelated model-b refresh behavior.
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        deadline_b,
        "caught readiness panic must not zero Admitted::valid_through"
    );
    let t2 = t1 + Duration::from_secs(1);
    assert_eq!(
        admitted.refresh(&clock, t2),
        (false, 0),
        "refresh before model-b's deadline must stay on fast path"
    );

    let t3 = t0 + MAX_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t3);
    assert_eq!(overloaded(&admitted, &lim_b, id_b), Some(true));
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
    assert_eq!(
        admitted.refresh(&clock, t3 + Duration::from_millis(1)),
        (false, 0)
    );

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
        assert_eq!(
            admitted.reported(&s1, &clock, t1),
            1,
            "worker_a readiness panic must be isolated"
        );
        assert_eq!(overloaded(&admitted, &lim_a, id_a), before_sweep);
        assert_eq!(admitted.kept.lock().last_cursor, s1.cursor());

        // Keep worker_a armed while worker_b crosses its overload limit.
        let t2 = t1 + Duration::from_secs(1);
        monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(10), t2);
        monitor.flush_pushed_for_test();
        let s2 = monitor.load_snapshot();
        let replayed: Vec<&str> = s2
            .changed_since(s1.cursor())
            .expect("incremental replay window must stay in range")
            .collect();
        assert_eq!(replayed, vec![worker_b.url()]);

        assert_eq!(admitted.reported(&s2, &clock, t2), 1);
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
        assert_eq!(
            admitted.reported(&fixture.s1, &clock, t1),
            1,
            "readiness panic after withdrawal must be isolated"
        );
        assert_eq!(admitted.kept.lock().last_cursor, fixture.s1.cursor());
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
        let veto_after_panic = overloaded(&admitted, &lim_a, id_a);

        panic_flag.store(false, SeqCst);
        assert_eq!(admitted.reported(&fixture.s1, &clock, t2), 0);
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
        assert_eq!(
            admitted.reported(&fixture.s1, &clock, t1),
            1,
            "readiness panic after withdrawal must be isolated"
        );
        assert_eq!(admitted.kept.lock().last_cursor, fixture.s1.cursor());
        assert_eq!(
            overloaded(&admitted, &lim_a, id_a),
            Some(true),
            "uncounted mixed queue rule keeps worker vetoed while readiness read panics"
        );
        assert!(
            !lim_a.open(),
            "withdrawal must close queue latch before readiness read panics"
        );
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[0].load(SeqCst), 0);
        assert_eq!(lim_a.counted[1].load(SeqCst), 0);

        assert_eq!(admitted.reported(&fixture.s1, &clock, t2), 1);
        assert_eq!(
            admitted.kept.lock().last_cursor,
            fixture.s1.cursor(),
            "replay must advance last_cursor"
        );
        assert_eq!(overloaded(&admitted, &lim_a, id_a), Some(true));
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
        assert!(
            lim_a.open(),
            "recovery sweep normalizes absent report to zero on mixed queue rule"
        );
        assert_eq!(lim_a.pools[0].free[0].load(SeqCst), 1);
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

async fn start_loads_server(
    queued: i32,
) -> (String, Arc<AtomicBool>, JoinSet<Result<(), std::io::Error>>) {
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
                    Json(one_rank_load_reqs_only(queued, 0.0, 0.0))
                }
            }
        }),
    );
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });
    (url, serve_empty, server)
}

#[tokio::test]
async fn withdrawn_prefill_does_not_open_closed_priority_band_before_later_readiness_panic() {
    let (url_b, serve_empty_b, mut server) = start_loads_server(10).await;
    let registry = Arc::new(WorkerRegistry::new());
    let prefill_a = ready_worker("http://band-prefill-a:8000", MODEL);
    let prefill_b = ready_worker(&url_b, "poll-band-b");
    let decode_c = ready_worker("http://band-decode-c:8000", MODEL);
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_d = panicking_readiness(
        ready_worker("http://band-panic-d:8000", "model-d"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    for w in [&prefill_a, &prefill_b, &decode_c, &worker_d] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_b = WorkerGroupKey {
        model_id: "poll-band-b".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();

    monitor.apply_pushed_load(&prefill_a, 0, &PlainQueuedSample(10), poll_at);
    monitor.apply_pushed_load(&decode_c, 0, &PlainQueuedSample(5), poll_at);
    monitor.apply_pushed_load(&worker_d, 0, &PlainQueuedSample(0), poll_at);
    monitor.flush_pushed_for_test();
    poll_group_once_for_test(&monitor, &group_b, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    assert!(
        s0.report_for(&prefill_b)
            .is_some_and(|(r, _)| r.total_waiting_reqs() == 10),
        "initial poll must publish overloaded prefill B"
    );

    let t_step = poll_at + interval;
    monitor.apply_pushed_load(&prefill_a, 0, &PlainQueuedSample(5), t_step);
    monitor.flush_pushed_for_test();
    serve_empty_b.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_b, interval, t_step).await;
    monitor.apply_pushed_load(&decode_c, 0, &PlainQueuedSample(10), t_step);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_d, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&prefill_b),
        Some(LoadUpdate::Withdrawn(_))
    ));
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("four updates must fit in incremental replay window")
        .collect();
    assert_eq!(
        changed,
        vec![
            prefill_a.url(),
            prefill_b.url(),
            decode_c.url(),
            worker_d.url(),
        ]
    );

    monitor.apply_pushed_load(
        &decode_c,
        0,
        &PlainQueuedSample(5),
        t_step + Duration::from_secs(1),
    );
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    server.abort_all();

    let id_a = worker_id(&*prefill_a);
    let id_b = worker_id(&*prefill_b);
    let id_c = worker_id(&*decode_c);
    let id_d = worker_id(&*worker_d);
    let prefills: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&prefill_a), Arc::clone(&prefill_b)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_c)]);
    let list_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_d)]);

    for panic_flag in [&panic_rs, &panic_st] {
        let mut admitted = Admitted::new(2);
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..queued_and_sent(10.0)
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..queued_and_sent(10.0)
        };
        let entries = BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                limit_percent: 100,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                ..BandTerms::default()
            },
        ]);
        admitted.admit(
            "pair-bands",
            (-100, -1),
            vec![prefill_rule, decode_rule],
            Hold {
                enforce: true,
                entries,
                ..COUNT_ONLY
            },
            [0],
        );
        admitted.admit(
            "other",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [1],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pair-bands");
        let lim_d = admitted.load_limits(1, "model-d").expect("other");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t1 + Duration::from_secs(1);

        admitted.staffed(
            &lim,
            0,
            (&prefills, &[id_a, id_b], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim, 1, (&decodes, &[id_c], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim_d, 0, (&list_d, &[id_d], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        assert_eq!(lim.pools[0].free[0].load(SeqCst), 0);
        assert_eq!(lim.pools[0].free[1].load(SeqCst), 0);
        assert_eq!(lim.pools[1].free[0].load(SeqCst), 1);
        assert_eq!(lim.pools[1].free[1].load(SeqCst), 0);
        assert!(
            !lim.open_at(0),
            "100% band starts closed on overloaded prefills"
        );
        assert!(!lim.open_at(1), "50% band starts closed");

        panic_flag.store(true, SeqCst);
        assert_eq!(
            admitted.reported(&s1, &clock, t1),
            1,
            "worker_d readiness panic must be isolated"
        );

        // Prefill A reopens the 100% band at 5/10; withdrawn prefill B normalizes to 0/10 on both bands.
        assert_eq!(lim.pools[0].free[0].load(SeqCst), 2);
        assert_eq!(lim.pools[0].free[1].load(SeqCst), 1);
        assert_eq!(lim.pools[1].free[0].load(SeqCst), 0);
        assert_eq!(lim.pools[1].free[1].load(SeqCst), 0);
        assert!(
            !lim.open_at(0),
            "withdrawal must not open a previously closed 100% band mid-pass before a later readiness panic"
        );
        assert!(!lim.open_at(1), "50% band must remain closed");
        assert!(!lim.open());

        panic_flag.store(false, SeqCst);
        admitted.reported(&s1, &clock, t2);
        assert!(
            !lim.open_at(0),
            "100% band must remain closed on replay while decode C is still at 10"
        );
        assert!(!lim.open_at(1));

        let t3 = t2 + Duration::from_secs(1);
        admitted.reported(&s2, &clock, t3);
        assert!(
            lim.open_at(0),
            "100% band must open once decode recovers and the pass finishes relatching"
        );
        assert!(
            !lim.open_at(1),
            "50% band must stay closed at 5/10 on prefill A and decode C"
        );
    }
}

#[tokio::test]
async fn mid_read_withdrawal_does_not_let_sized_ticket_book_when_no_worker_fits() {
    let (url_a, serve_empty_a, mut server) = start_loads_server(9).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-fit-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://fit-worker-b:8000", MODEL);
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-fit-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(9), poll_at);
    monitor.flush_pushed_for_test();
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    assert!(
        s0.report_for(&worker_a)
            .is_some_and(|(r, _)| r.total_waiting_reqs() == 9),
        "initial poll must publish worker A at 9 queued"
    );

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("withdrawal must stay in incremental replay window")
        .collect();
    assert_eq!(changed, vec![worker_a.url()]);
    server.abort_all();

    let id_a = worker_id(&*worker_a);
    let id_b = worker_id(&*worker_b);
    let list_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]);
    let two_tokens = Part {
        tokens: 2,
        uncached: 0,
        output: 0,
    };
    let one_token = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };

    for queue_order in [QueueOrder::FirstFit, QueueOrder::BestFit] {
        for panic_flag in [&panic_rs, &panic_st] {
            let mut admitted = Admitted::new(1);
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let rule = load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
                10.0,
                Some(&tally),
            );
            let entries = BandEntries::of([BandTerms {
                bands: (i32::MIN, -1),
                queue_order,
                ..BandTerms::default()
            }]);
            admitted.admit(
                "sized-fit",
                (i32::MIN, -1),
                vec![rule],
                Hold {
                    enforce: true,
                    entries,
                    ..COUNT_ONLY
                },
                [0],
            );
            let admitted = Arc::new(admitted);
            let lim = admitted.load_limits(0, MODEL).expect("sized-fit");
            let clock = Arc::new(DecisionClock::new());
            let t0 = Instant::now();
            let t1 = t0 + Duration::from_secs(1);

            admitted.staffed(
                &lim,
                0,
                (&list_ab, &[id_a, id_b], None),
                Some(&s0),
                &clock,
                t0,
            );
            admitted.reported(&s0, &clock, t0);
            assert_eq!(lim.pools[0].free[0].load(SeqCst), 2);
            let book_sized = |part: Part| {
                let entries = &lim.hold().entries;
                assert!(entries.sizes(-1));
                let under = Under {
                    part,
                    level: entries.level_of(-1),
                };
                lim.fits(under, FIRST) && lim.book(under, FIRST)
            };

            assert!(
                !book_sized(two_tokens),
                "{queue_order:?}: neither 9/10 worker fits a 2-token ticket at baseline"
            );
            assert_eq!(lim.pools[0].turns_out.load(SeqCst), 0);

            panic_flag.store(true, SeqCst);
            let injected = Arc::new(AtomicBool::new(false));
            let injected_hook = Arc::clone(&injected);
            let admitted_hook = Arc::clone(&admitted);
            let s1_hook = Arc::clone(&s1);
            let clock_hook = Arc::clone(&clock);
            let _hook = on_takes_step(move |who| {
                if who == id_a && !injected_hook.swap(true, SeqCst) {
                    assert_eq!(
                        admitted_hook.reported(&s1_hook, &clock_hook, t1),
                        1,
                        "worker A readiness panic on withdrawal must be isolated"
                    );
                }
            });

            let booked = book_sized(two_tokens);
            drop(_hook);
            panic_flag.store(false, SeqCst);

            assert!(
                injected.load(SeqCst),
                "mid-read withdrawal hook must run on worker A"
            );
            assert!(
                !booked,
                "{queue_order:?}: mid-read withdrawal must not let a 2-token ticket book when no worker fits"
            );
            assert_eq!(
                lim.pools[0].turns_out.load(SeqCst),
                0,
                "{queue_order:?}: failed booking must not retain a turn"
            );
            assert_eq!(
                lim.pools[0].free[0].load(SeqCst),
                1,
                "worker B must remain the sole free worker at 9/10"
            );
            assert!(
                book_sized(one_token),
                "{queue_order:?}: a 1-token ticket must still fit on worker B"
            );
            lim.unbook(FIRST);
        }
    }
}

fn pair_band_entries() -> BandEntries {
    BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            limit_percent: 100,
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        },
    ])
}

#[tokio::test]
async fn restate_closing_decode_pool_latches_upper_band_before_later_readiness_panic() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill_a = ready_worker("http://open-band-prefill-a:8000", MODEL);
    let prefill_b = ready_worker("http://open-band-prefill-b:8000", MODEL);
    let decode_c = ready_worker("http://open-band-decode-c:8000", MODEL);
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_d = panicking_readiness(
        ready_worker("http://open-band-panic-d:8000", "model-d"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    for w in [&prefill_a, &prefill_b, &decode_c, &worker_d] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let t_poll = Instant::now();
    for (w, q) in [
        (&prefill_a, 5),
        (&prefill_b, 5),
        (&decode_c, 5),
        (&worker_d, 0),
    ] {
        monitor.apply_pushed_load(w, 0, &PlainQueuedSample(q), t_poll);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let t_step = t_poll + Duration::from_secs(1);
    monitor.apply_pushed_load(&decode_c, 0, &PlainQueuedSample(10), t_step);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_d, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("two updates stay in incremental replay window")
        .collect();
    assert_eq!(changed, vec![decode_c.url(), worker_d.url()]);

    monitor.apply_pushed_load(
        &decode_c,
        0,
        &PlainQueuedSample(5),
        t_step + Duration::from_secs(1),
    );
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();

    let id_a = worker_id(&*prefill_a);
    let id_b = worker_id(&*prefill_b);
    let id_c = worker_id(&*decode_c);
    let id_d = worker_id(&*worker_d);
    let prefills: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&prefill_a), Arc::clone(&prefill_b)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_c)]);
    let list_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_d)]);

    for panic_flag in [&panic_rs, &panic_st] {
        let mut admitted = Admitted::new(2);
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..queued_and_sent(10.0)
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..queued_and_sent(10.0)
        };
        admitted.admit(
            "pair-bands",
            (-100, -1),
            vec![prefill_rule, decode_rule],
            Hold {
                enforce: true,
                entries: pair_band_entries(),
                ..COUNT_ONLY
            },
            [0],
        );
        admitted.admit(
            "other",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [1],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pair-bands");
        let lim_d = admitted.load_limits(1, "model-d").expect("other");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t1 + Duration::from_secs(1);
        let t3 = t2 + Duration::from_secs(1);

        admitted.staffed(
            &lim,
            0,
            (&prefills, &[id_a, id_b], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim, 1, (&decodes, &[id_c], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim_d, 0, (&list_d, &[id_d], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        assert!(lim.open_at(0), "100% band starts open");
        assert!(!lim.open_at(1), "50% band starts closed");

        panic_flag.store(true, SeqCst);
        assert_eq!(
            admitted.reported(&s1, &clock, t1),
            1,
            "worker_d readiness panic must be isolated"
        );

        assert_eq!(lim.pools[1].free[0].load(SeqCst), 0);
        assert!(
            !lim.open_at(0),
            "restating decode C to 10 must close the 100% band before a later readiness panic"
        );
        assert!(!lim.open_at(1));
        assert!(!lim.open());

        panic_flag.store(false, SeqCst);
        admitted.reported(&s1, &clock, t2);
        assert!(!lim.open_at(0));

        admitted.reported(&s2, &clock, t3);
        assert!(lim.open_at(0), "100% band reopens once decode C recovers");
        assert!(!lim.open_at(1));
    }
}

#[tokio::test]
async fn withdrawn_prefill_closes_upper_band_when_peer_decode_pool_filled_earlier_before_readiness_panic(
) {
    let (url_b, serve_empty_b, mut server) = start_loads_server(5).await;
    let registry = Arc::new(WorkerRegistry::new());
    let prefill_a = ready_worker("http://peer-band-prefill-a:8000", MODEL);
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let prefill_b = panicking_readiness(
        ready_worker(&url_b, "poll-peer-b"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let decode_c = ready_worker("http://peer-band-decode-c:8000", MODEL);
    for w in [&prefill_a, &prefill_b, &decode_c] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_b = WorkerGroupKey {
        model_id: "poll-peer-b".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();

    monitor.apply_pushed_load(&prefill_a, 0, &PlainQueuedSample(5), poll_at);
    monitor.apply_pushed_load(&decode_c, 0, &PlainQueuedSample(5), poll_at);
    monitor.flush_pushed_for_test();
    poll_group_once_for_test(&monitor, &group_b, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    assert!(s0
        .report_for(&prefill_b)
        .is_some_and(|(r, _)| r.total_waiting_reqs() == 5));

    let t_step = poll_at + interval;
    monitor.apply_pushed_load(&decode_c, 0, &PlainQueuedSample(10), t_step);
    monitor.flush_pushed_for_test();
    serve_empty_b.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_b, interval, t_step).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&prefill_b),
        Some(LoadUpdate::Withdrawn(_))
    ));
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("two updates stay in incremental replay window")
        .collect();
    assert_eq!(changed, vec![decode_c.url(), prefill_b.url()]);

    monitor.apply_pushed_load(
        &decode_c,
        0,
        &PlainQueuedSample(5),
        t_step + Duration::from_secs(1),
    );
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    server.abort_all();

    let id_a = worker_id(&*prefill_a);
    let id_b = worker_id(&*prefill_b);
    let id_c = worker_id(&*decode_c);
    let prefills: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&prefill_a), Arc::clone(&prefill_b)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_c)]);

    for panic_flag in [&panic_rs, &panic_st] {
        let mut admitted = Admitted::new(1);
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..queued_and_sent(10.0)
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..queued_and_sent(10.0)
        };
        admitted.admit(
            "pair-bands",
            (-100, -1),
            vec![prefill_rule, decode_rule],
            Hold {
                enforce: true,
                entries: pair_band_entries(),
                ..COUNT_ONLY
            },
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pair-bands");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t1 + Duration::from_secs(1);
        let t3 = t2 + Duration::from_secs(1);

        admitted.staffed(
            &lim,
            0,
            (&prefills, &[id_a, id_b], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim, 1, (&decodes, &[id_c], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        assert_eq!(lim.pools[0].free[0].load(SeqCst), 2);
        assert_eq!(lim.pools[1].free[0].load(SeqCst), 1);
        assert!(lim.open_at(0), "100% band starts open");
        assert!(!lim.open_at(1), "50% band starts closed");

        panic_flag.store(true, SeqCst);
        assert_eq!(
            admitted.reported(&s1, &clock, t1),
            1,
            "prefill_b readiness panic must be isolated"
        );

        assert_eq!(lim.pools[0].free[0].load(SeqCst), 1);
        assert_eq!(lim.pools[1].free[0].load(SeqCst), 0);
        assert!(
            !lim.open_at(0),
            "upper band must close when peer decode pool filled before withdrawal readiness panic"
        );
        assert!(!lim.open_at(1));
        assert!(!lim.open());

        panic_flag.store(false, SeqCst);
        admitted.reported(&s1, &clock, t2);
        assert!(!lim.open_at(0));

        admitted.reported(&s2, &clock, t3);
        assert!(lim.open_at(0), "100% band reopens once decode C recovers");
        assert!(!lim.open_at(1));
    }
}

#[tokio::test]
async fn withdrawal_does_not_recount_completed_sends_on_independent_send_limit() {
    let (url_a, serve_empty_a, mut server) = start_loads_server(0).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-send-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-send-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    assert!(s0
        .report_for(&worker_a)
        .is_some_and(|(r, _)| r.total_waiting_reqs() == 0));

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let id_a = worker_id(&*worker_a);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);

    for panic_flag in [None, Some(&panic_rs), Some(&panic_st)] {
        let mut admitted = Admitted::new(1);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let report_rule = load_limit(&[(QUEUED, 1.0)], 10.0, None);
        let send_rule = LoadLimitRule {
            index: 1,
            reopen: 50,
            ..load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally))
        };
        admitted.admit(
            "split-rules",
            (i32::MIN, -1),
            vec![report_rule, send_rule],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let admitted = Arc::new(admitted);
        let lim = admitted.load_limits(0, MODEL).expect("split-rules");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);

        admitted.staffed(&lim, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        assert_eq!(lim.pools[0].free[0].load(SeqCst), 1);
        assert_eq!(overloaded(&admitted, &lim, id_a), Some(false));

        let target = Target {
            id: id_a,
            ..Target::default()
        };
        let lease4 = Lease {
            issued_micros: clock.micros(t0),
            tokens: 4,
            ..Lease::default()
        };
        tally.dispatched(&lease4, &target, Side::Single, 0, || true);
        admitted.sent(
            id_a,
            0,
            Part {
                tokens: 4,
                uncached: 0,
                output: 0,
            },
        );
        tally.send_ended(0, (id_a, 0), &lease4, Side::Single, 0);
        admitted.ended_on((id_a, 0));

        if let Some(flag) = panic_flag {
            flag.store(true, SeqCst);
        }
        let injected = Arc::new(AtomicBool::new(false));
        let injected_hook = Arc::clone(&injected);
        let admitted_hook = Arc::clone(&admitted);
        let lim_hook = Arc::clone(&lim);
        let _hook = on_forget_step(move |who| {
            if who == id_a && !injected_hook.swap(true, SeqCst) {
                assert!(admitted_hook.record(
                    BookedKey::Seed(1),
                    &lim_hook,
                    Part {
                        tokens: 6,
                        uncached: 0,
                        output: 0,
                    },
                    FIRST,
                    &target,
                ));
            }
        });

        let faults = admitted.reported(&s1, &clock, t1);
        drop(_hook);
        if let Some(flag) = panic_flag {
            flag.store(false, SeqCst);
            assert_eq!(faults, 1, "armed readiness panic must be isolated");
        } else {
            assert_eq!(faults, 0, "unarmed withdrawal must succeed");
        }

        assert!(injected.load(SeqCst), "withdrawal hook must run");
        assert_eq!(
            overloaded(&admitted, &lim, id_a),
            Some(false),
            "6 live tokens during withdrawal must not recount completed 4-token send against 10/5 limit"
        );
        assert_eq!(
            lim.pools[0].free[0].load(SeqCst),
            1,
            "independent sent.tokens limit must stay open at 6/10"
        );
        assert!(lim.open());
    }
}

struct RecordingWake(AtomicBool);

impl Wake for RecordingWake {
    fn wake(self: Arc<Self>) {
        self.0.store(true, SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, SeqCst);
    }
}

fn recording_waker() -> (Arc<RecordingWake>, Waker) {
    let wake = Arc::new(RecordingWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&wake));
    (wake, waker)
}

fn placed_guard(placement: Placement<'_>) -> WorkerLoadGuard {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None).guard(None)
}

fn counting_hosted(spec: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(spec, &catalog, &[]).expect("spec validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn single_in_flight_and_queued_spec() -> PolicySpec {
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [{ "match": { "model": MODEL }, "profile": "p", "admission": "batch" }]
    }))
    .expect("policy spec");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 5, "metrics": [{ "name": "load.queued" }] },
                { "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
        }
    }))
    .expect("admission");
    spec.admissions.insert("batch".to_owned(), admission);
    spec
}

#[tokio::test]
async fn guard_release_during_withdrawal_wakes_waiter_after_readiness_panic() {
    let (url_a, serve_empty_a, mut server) = start_loads_server(0).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-wake-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-wake-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at).await;
    let s0 = monitor.load_snapshot();

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let id_a = worker_id(&*worker_a);
    let spec = single_in_flight_and_queued_spec();

    for panic_flag in [&panic_rs, &panic_st] {
        let engine = counting_hosted(&spec);
        let list = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let place = |ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                priority: -100,
                ticket,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
            })
        };

        let guard = placed_guard(place(None).expect("first request acquires sole in-flight slot"));
        assert_eq!(worker_a.load(), 1);
        let t0 = Instant::now();
        engine.reported(&s0, t0);
        assert_eq!(engine.upkeep_faults(), 0);

        let Err(Unplaced::Held(ticket)) = place(None) else {
            panic!("second request must wait while candidate.in_flight is at limit 1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        let (go_drop_tx, go_drop_rx) = mpsc::channel();
        let (dropped_tx, dropped_rx) = mpsc::channel();
        let rt = tokio::runtime::Handle::current();
        let releaser = thread::spawn(move || {
            let _entered = rt.enter();
            if go_drop_rx.recv_timeout(Duration::from_secs(5)).is_ok() {
                drop(guard);
                let _ = dropped_tx.send(());
            }
        });

        let lim = engine.with_spec(|spec| {
            spec.engine()
                .admitted()
                .expect("admitted")
                .load_limits(0, MODEL)
                .expect("batch")
        });
        let fired = Arc::new(AtomicBool::new(false));
        let fired_hook = Arc::clone(&fired);
        let lim_hook = Arc::clone(&lim);
        let _hook = on_forget_step(move |who| {
            if who == id_a && !fired_hook.swap(true, SeqCst) {
                go_drop_tx.send(()).expect("trigger guard drop");
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if dropped_rx.try_recv().is_ok() || lim_hook.pools[0].free[0].load(SeqCst) > 0 {
                        break;
                    }
                    thread::yield_now();
                }
            }
        });

        panic_flag.store(true, SeqCst);
        engine.reported(&s1, t0 + Duration::from_secs(1));
        drop(_hook);
        panic_flag.store(false, SeqCst);
        releaser.join().expect("releaser thread completes");

        assert!(fired.load(SeqCst), "withdrawal hook must run");
        assert_eq!(worker_a.load(), 0);
        assert_eq!(engine.upkeep_faults(), 1);
        assert!(
            woke.0.load(SeqCst),
            "guard release during withdrawal must wake waiter despite readiness panic"
        );
        tokio::select! {
            biased;
            res = turn => assert_eq!(res, Turn::Now),
            () = tokio::task::yield_now() => panic!("waiting ticket missed wake after withdrawal readiness panic"),
        }
    }
}

#[tokio::test]
async fn deferred_guard_release_during_restate_wakes_waiter_after_later_readiness_panic() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://defer-wake-a:8000", MODEL);
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_b = panicking_readiness(
        ready_worker("http://defer-wake-b:8000", "model-b"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let t_poll = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(0), t_poll);
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(0), t_poll);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let t_step = t_poll + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("two updates stay in incremental replay window")
        .collect();
    assert_eq!(changed, vec![worker_a.url(), worker_b.url()]);

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "batch_b" }
        ]
    }))
    .expect("two-model policy spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 5, "metrics": [{ "name": "load.queued" }] },
                { "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
        }
    }))
    .expect("admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 5, "metrics": [{ "name": "load.queued" }] }]
        }
    }))
    .expect("admission b");
    spec.admissions.insert("batch_a".to_owned(), adm_a);
    spec.admissions.insert("batch_b".to_owned(), adm_b);

    for panic_flag in [&panic_rs, &panic_st] {
        let engine = counting_hosted(&spec);
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        drop(
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
                })
                .expect("seed model-b worker in Admitted"),
        );

        let place_a = |ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                priority: -100,
                ticket,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
        };
        let guard =
            placed_guard(place_a(None).expect("first request acquires sole in-flight slot"));
        assert_eq!(worker_a.load(), 1);
        let t0 = Instant::now();
        engine.reported(&s0, t0);
        assert_eq!(engine.upkeep_faults(), 0);

        let Err(Unplaced::Held(ticket)) = place_a(None) else {
            panic!("second request must wait while candidate.in_flight is at limit 1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        let (go_drop_tx, go_drop_rx) = mpsc::channel();
        let (dropped_tx, dropped_rx) = mpsc::channel();
        let rt = tokio::runtime::Handle::current();
        let releaser = thread::spawn(move || {
            let _entered = rt.enter();
            if go_drop_rx.recv_timeout(Duration::from_secs(5)).is_ok() {
                drop(guard);
                let _ = dropped_tx.send(());
            }
        });

        struct ClearLookGuard;
        impl Drop for ClearLookGuard {
            fn drop(&mut self) {
                look::clear_the_look();
            }
        }

        let fired = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicBool::new(false));
        let fired_hook = Arc::clone(&fired);
        let completed_hook = Arc::clone(&completed);
        let _clear_look = ClearLookGuard;
        // Inside the restate's turn and before it holds `judging`, which the release takes.
        look::at_the_look(move || {
            if !fired_hook.swap(true, SeqCst)
                && go_drop_tx.send(()).is_ok()
                && dropped_rx.recv_timeout(Duration::from_secs(5)).is_ok()
            {
                completed_hook.store(true, SeqCst);
            }
        });

        panic_flag.store(true, SeqCst);
        engine.reported(&s1, t0 + Duration::from_secs(1));
        drop(_clear_look);
        panic_flag.store(false, SeqCst);
        releaser.join().expect("releaser thread completes");

        assert!(fired.load(SeqCst), "restate turn hook must run");
        assert!(
            completed.load(SeqCst),
            "deferred guard drop handshake must complete without blocking on kept"
        );
        assert_eq!(worker_a.load(), 0);
        assert_eq!(engine.upkeep_faults(), 1);
        assert!(
            woke.0.load(SeqCst),
            "deferred guard release drained before later readiness panic must wake waiter"
        );
        tokio::select! {
            biased;
            res = turn => assert_eq!(res, Turn::Now),
            () = tokio::task::yield_now() => panic!("waiting ticket missed owed wake after failed publication"),
        }
    }
}

#[derive(Debug)]
struct PanicsAtItsDrop(Arc<AtomicBool>);

impl Lifecycle for PanicsAtItsDrop {}

impl Picker for PanicsAtItsDrop {
    fn name(&self) -> &'static str {
        "panics-at-its-drop"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

impl Drop for PanicsAtItsDrop {
    fn drop(&mut self) {
        assert!(!self.0.load(SeqCst), "retired stage drop panicked");
    }
}

fn reload_spec(generation: u64, pick: &str) -> PolicySpec {
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": pick }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("reload policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 5, "metrics": [{ "name": "load.queued" }] }]
        }
    }))
    .expect("batch admission");
    spec.admissions.insert("batch".to_owned(), adm);
    spec
}

#[tokio::test]
async fn load_publication_after_policy_reload_catches_retired_stage_drop_panic() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = ready_worker("http://reload-drop:8000", MODEL);
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &PlainQueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    monitor.apply_pushed_load(
        &worker,
        0,
        &PlainQueuedSample(1),
        t0 + Duration::from_secs(1),
    );
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();

    // Path 1: direct `reported` catches a retired stage's drop panic inside `in_force()`.
    let armed_direct = Arc::new(AtomicBool::new(false));
    let mut stages_direct = StageRegistry::builtin().holding_requests();
    let flag_direct = Arc::clone(&armed_direct);
    stages_direct
        .picker("panics-at-its-drop", move || {
            Box::new(PanicsAtItsDrop(Arc::clone(&flag_direct)))
        })
        .expect("free picker name");
    let gen1_direct =
        AppliedSpec::validate_in(&reload_spec(1, "panics-at-its-drop"), &stages_direct, &[])
            .expect("gen1 validates");
    let gen2_direct = AppliedSpec::validate_in(&reload_spec(2, "random"), &stages_direct, &[])
        .expect("gen2 validates");
    let engine_direct = InProcess::new(gen1_direct);
    engine_direct.reported(&s0, t0);
    assert_eq!(engine_direct.upkeep_faults(), 0);
    engine_direct.apply(gen2_direct).expect("apply gen2");
    armed_direct.store(true, SeqCst);
    let direct_res = catch_unwind(AssertUnwindSafe(|| {
        engine_direct.reported(&s1, t0 + Duration::from_secs(1));
    }));
    armed_direct.store(false, SeqCst);

    // Path 2: shared upkeep task feed branch survives a retired stage drop panic on publication.
    let armed_task = Arc::new(AtomicBool::new(false));
    let mut stages_task = StageRegistry::builtin().holding_requests();
    let flag_task = Arc::clone(&armed_task);
    stages_task
        .picker("panics-at-its-drop", move || {
            Box::new(PanicsAtItsDrop(Arc::clone(&flag_task)))
        })
        .expect("free picker name");
    let gen1_task =
        AppliedSpec::validate_in(&reload_spec(1, "panics-at-its-drop"), &stages_task, &[])
            .expect("gen1 task validates");
    let gen2_task = AppliedSpec::validate_in(&reload_spec(2, "random"), &stages_task, &[])
        .expect("gen2 task validates");
    let engine_task: &'static InProcess = Box::leak(Box::new(InProcess::new(gen1_task)));
    engine_task.set_loads(monitor.subscribe());
    let mut tasks = JoinSet::new();
    let handle = tasks.spawn(async move {
        engine_task.run().await;
    });
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert!(!handle.is_finished(), "upkeep task running");
    assert_eq!(engine_task.upkeep_faults(), 0);

    engine_task
        .apply(gen2_task)
        .expect("apply gen2 on task engine");
    armed_task.store(true, SeqCst);
    monitor.apply_pushed_load(
        &worker,
        0,
        &PlainQueuedSample(2),
        t0 + Duration::from_secs(2),
    );
    monitor.flush_pushed_for_test();
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine_task.upkeep_faults() == 0 && !handle.is_finished() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    armed_task.store(false, SeqCst);
    assert!(
        !handle.is_finished(),
        "load publication after reload must not terminate the shared upkeep task"
    );
    assert_eq!(engine_task.upkeep_faults(), 1);
    assert!(
        direct_res.is_ok(),
        "engine.reported must catch retired stage drop panic in in_force()"
    );
    assert_eq!(engine_direct.upkeep_faults(), 1);

    let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    drop(
        engine_task
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
            })
            .expect("seed worker under gen2"),
    );
    let id = worker_id(&*worker);
    let gen2_verdict = || {
        engine_task.with_spec(|spec| {
            let admitted = spec.engine().admitted().expect("gen2 admitted");
            let limits = admitted.load_limits(0, MODEL).expect("gen2 batch limits");
            overloaded(admitted, &limits, id)
        })
    };
    assert_eq!(gen2_verdict(), Some(false));
    monitor.apply_pushed_load(
        &worker,
        0,
        &PlainQueuedSample(10),
        t0 + Duration::from_secs(3),
    );
    monitor.flush_pushed_for_test();
    let deadline = Instant::now() + Duration::from_secs(5);
    while gen2_verdict() != Some(true) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tasks.abort_all();
    assert_eq!(
        gen2_verdict(),
        Some(true),
        "shared upkeep task must continue applying load publications after caught drop panic"
    );
}

#[tokio::test]
async fn reopening_worker_before_nested_guard_drop_during_peer_live_load_read_does_not_deadlock() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://nested-lock-a:8000", MODEL);
    let worker_b = ready_worker("http://nested-lock-b:8000", "model-b");
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_c = panicking_readiness(
        ready_worker("http://nested-lock-c:8000", "model-c"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    assert!(registry.register(Arc::clone(&worker_c)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let t_poll = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(10), t_poll);
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(0), t_poll);
    monitor.apply_pushed_load(&worker_c, 0, &PlainQueuedSample(0), t_poll);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let t_step = t_poll + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(0), t_step);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_c, 0, &PlainQueuedSample(1), t_step);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("three updates stay in incremental replay window")
        .collect();
    assert_eq!(
        changed,
        vec![worker_a.url(), worker_b.url(), worker_c.url()]
    );

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "batch_b" },
            { "match": { "model": "model-c" }, "profile": "p", "admission": "batch_c" }
        ]
    }))
    .expect("three-model policy spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 5, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
        }
    }))
    .expect("admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 5, "metrics": [{ "name": "load.queued" }] },
                { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        }
    }))
    .expect("admission b");
    let adm_c: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 5, "metrics": [{ "name": "load.queued" }] }]
        }
    }))
    .expect("admission c");
    spec.admissions.insert("batch_a".to_owned(), adm_a);
    spec.admissions.insert("batch_b".to_owned(), adm_b);
    spec.admissions.insert("batch_c".to_owned(), adm_c);

    for panic_flag in [None, Some(&panic_rs), Some(&panic_st)] {
        let engine = counting_hosted(&spec);
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        let list_c = PublishedList::new(Arc::from([Arc::clone(&worker_c)]));

        drop(
            engine
                .place(&PlaceRequest {
                    priority: 0,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
                })
                .expect("seed a"),
        );
        let guard_b = placed_guard(
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
                })
                .expect("seed b with active in-flight guard"),
        );
        drop(
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ..PlaceRequest::of("model-c", WorkerLists::Single(list_c.lent()))
                })
                .expect("seed c"),
        );
        assert_eq!(worker_b.load(), 1);

        let t0 = Instant::now();
        engine.reported(&s0, t0);
        assert_eq!(engine.upkeep_faults(), 0);

        let Err(Unplaced::Held(ticket_a)) = engine.place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
        }) else {
            panic!("worker_a at queued=10 must hold incoming request");
        };
        let mut turn_a = Box::pin(engine.turn(ticket_a));
        let (woke_a, waker_a) = recording_waker();
        let mut cx_a = Context::from_waker(&waker_a);
        assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));
        assert!(!woke_a.0.load(SeqCst));

        if let Some(flag) = panic_flag {
            flag.store(true, SeqCst);
        }
        let hook_ran = Arc::new(AtomicBool::new(false));
        let hook_ran_c = Arc::clone(&hook_ran);
        let (done_tx, done_rx) = mpsc::channel();
        let rt = tokio::runtime::Handle::current();
        let s1_t = Arc::clone(&s1);
        let t1 = t0 + Duration::from_secs(1);
        let runner = thread::spawn(move || {
            let _entered = rt.enter();
            at_the_in_flight_read(move || {
                hook_ran_c.store(true, SeqCst);
                drop(guard_b);
            });
            engine.reported(&s1_t, t1);
            let _ = done_tx.send(());
        });

        let finished = done_rx.recv_timeout(Duration::from_secs(3)).is_ok();
        if let Some(flag) = panic_flag {
            flag.store(false, SeqCst);
        }
        if !finished {
            // Avoid blocking test unwind on the ticket file lock held by the deadlocked runner.
            std::mem::forget(turn_a);
            panic!(
                "nested guard drop during peer live-load read must not deadlock reported() on kept"
            );
        }
        runner.join().expect("reported thread finishes cleanly");
        assert!(hook_ran.load(SeqCst), "live-load read hook must run");
        assert_eq!(worker_b.load(), 0);
        let expected_faults = u64::from(panic_flag.is_some());
        assert_eq!(engine.upkeep_faults(), expected_faults);
        assert!(
            woke_a.0.load(SeqCst),
            "reopened worker_a must wake its waiter after kept unlocks"
        );
        tokio::select! {
            biased;
            res = turn_a => assert_eq!(res, Turn::Now),
            () = tokio::task::yield_now() => panic!("waiting ticket missed wake after publication"),
        }
    }
}

#[tokio::test]
async fn failed_sweep_after_host_share_tightening_does_not_grant_aged_ticket() {
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker = panicking_readiness(
        ready_worker("http://share-panic:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "random" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("share auto policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "limit_percent": 50,
                    "starvation_threshold_ms": 100
                }
            ]
        }
    }))
    .expect("auto-share banded admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        let mut active = Vec::new();
        for _ in 0..5 {
            let mut placement = engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
                })
                .expect("first five picks fit within 1-host limit 10");
            placement.sent(Side::Single);
            active.push(placement);
        }

        let Err(Unplaced::Held(aged_ticket)) = engine.place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        }) else {
            panic!("50% band must hold when 5/10 active picks fill the 50% ceiling");
        };
        let mut turn = pin!(engine.turn(aged_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        // Switch from 1 host to 2 hosts (full-band ceiling drops from 10 to 5) and panic readiness.
        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        let t_aged = Instant::now() + Duration::from_secs(1);
        panic_flag.store(true, SeqCst);
        engine.upkeep(t_aged);
        assert_eq!(engine.upkeep_faults(), 1);

        assert!(
            !woke.0.load(SeqCst),
            "failed sweep after share tightening must not grant aged ticket against stale free"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // A full-band arrival also must not bypass into a 6th request while the room is unreconciled.
        let sixth = engine.place(&PlaceRequest {
            priority: 100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        });
        let Err(Unplaced::Held(sixth_ticket)) = sixth else {
            panic!(
                "full-band arrival must be held while tightened share is unreconciled: {sixth:?}"
            );
        };
        engine.give_up(sixth_ticket, ReleaseReason::ClientGone);

        // Once readiness recovers, the next sweep reconciles free=0 under the 2-host share of 5.
        panic_flag.store(false, SeqCst);
        engine.upkeep(t_aged + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);
        assert!(
            !woke.0.load(SeqCst),
            "5 active picks still fill the reconciled 2-host limit of 5"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Releasing one active pick drops active sends to 4/5 so the next sweep wakes the aged ticket.
        active.pop();
        engine.upkeep(t_aged + Duration::from_secs(2));
        assert!(
            woke.0.load(SeqCst),
            "releasing one active pick opens the 5th slot"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let mut fifth = engine
            .place(&PlaceRequest {
                priority: 0,
                ticket: Some(aged_ticket),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
            })
            .expect("aged ticket places into the freed 5th slot under 2 hosts");
        fifth.sent(Side::Single);
        drop(fifth);
        drop(active);
    }
}

#[tokio::test]
async fn persistent_readiness_panic_after_host_share_tightening_keeps_healthy_peer_admitting() {
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://share-panic-a:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://share-healthy-b:8000", MODEL);

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("share auto policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "limit_percent": 50,
                    "starvation_threshold_ms": 100
                }
            ]
        }
    }))
    .expect("auto-share banded admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        let list_ab = PublishedList::new(Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        // Join all three lists into the same pool and put 5/10 active picks on worker_a.
        let mut active_a = Vec::new();
        for _ in 0..5 {
            let mut placement = engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
                })
                .expect("five picks on worker_a fit within 1-host limit 10");
            placement.sent(Side::Single);
            active_a.push(placement);
        }
        drop(
            engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
                })
                .expect("worker_b joins the shared pool"),
        );
        drop(
            engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_ab.lent()))
                })
                .expect("combined list joins the shared pool"),
        );

        // Tighten from 1 to 2 hosts (limit 10 -> 5) and keep worker_a panicking across 3 sweeps.
        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_flag.store(true, SeqCst);
        for step in 1..=3 {
            engine.upkeep(t0 + Duration::from_secs(step));
            assert_eq!(engine.upkeep_faults(), step);
        }

        // Healthy worker_b still admits up to its tightened 2-host limit of 5 while worker_a panics.
        let mut active_b = Vec::new();
        for pick in 0..5 {
            let mut placement = engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
                })
                .unwrap_or_else(|err| {
                    panic!(
                        "healthy peer must still admit pick {pick} under tightened share while panicking worker stays isolated: {err:?}"
                    )
                });
            placement.sent(Side::Single);
            active_b.push(placement);
        }

        // A 6th pick holds because worker_b is full at 5/5 and worker_a's stale room is neutralized.
        let Err(Unplaced::Held(aged_ticket)) = engine.place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
        }) else {
            panic!("6th pick must hold once worker_b reaches 5/5 and worker_a is isolated");
        };
        let mut turn = pin!(engine.turn(aged_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Another sweep past starvation_threshold_ms while worker_a still panics must not grant it.
        let t_aged = (t0 + Duration::from_secs(3)).max(Instant::now()) + Duration::from_secs(1);
        engine.upkeep(t_aged);
        assert_eq!(engine.upkeep_faults(), 4);
        assert!(
            !woke.0.load(SeqCst),
            "panicking worker_a must not grant aged ticket against unreconciled room"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Releasing one pick on worker_b opens a slot and grants the aged ticket while worker_a still panics.
        active_b.pop();
        engine.upkeep(t_aged + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 5);
        assert!(
            woke.0.load(SeqCst),
            "healthy worker_b freeing a slot must wake the aged ticket while worker_a still panics"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let mut turned = engine
            .place(&PlaceRequest {
                priority: 0,
                ticket: Some(aged_ticket),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
            })
            .expect("aged ticket places on healthy worker_b");
        turned.sent(Side::Single);
        active_b.push(turned);

        // Even if worker_a stops panicking before the next sweep, worker_a remains vetoed until restated.
        active_b.pop();
        panic_flag.store(false, SeqCst);
        for _ in 0..2 {
            let picked = engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_ab.lent()))
                })
                .expect("combined list still places on healthy worker_b");
            assert_eq!(
                picked.worker.url(),
                worker_b.url(),
                "combined list must route to healthy worker_b, never unreconciled worker_a"
            );
            drop(picked);
        }
        let mut refill_b = engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_ab.lent()))
            })
            .expect("combined list refills healthy worker_b to 5/5");
        assert_eq!(refill_b.worker.url(), worker_b.url());
        refill_b.sent(Side::Single);
        active_b.push(refill_b);

        // Recovery sweep reconciles worker_a at 5/5 (still full), then dropping one pick reopens worker_a.
        engine.upkeep(t_aged + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 5);
        let full = engine.place(&PlaceRequest {
            priority: 100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
        });
        let Err(Unplaced::Held(full_ticket)) = full else {
            panic!("worker_a still at 5/5 after recovery sweep must hold: {full:?}");
        };
        engine.give_up(full_ticket, ReleaseReason::ClientGone);

        active_a.pop();
        engine.upkeep(t_aged + Duration::from_secs(3));
        assert_eq!(engine.upkeep_faults(), 5);
        let recovered = engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("worker_a admits again once reconciled at 4/5 under 2 hosts");
        assert_eq!(recovered.worker.url(), worker_a.url());
        drop(recovered);
        drop(active_b);
        drop(active_a);
    }
}

#[tokio::test]
async fn mixed_report_and_send_rule_keeps_share_isolated_worker_vetoed_while_unreported() {
    let (url_a, serve_empty_a, mut server) = start_loads_server(12).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-mixed-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://mixed-iso-b:8000", MODEL);
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-mixed-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();

    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(0), poll_at);
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(0), poll_at);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));

    serve_empty_a.store(false, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + 2 * interval).await;
    let s2 = monitor.load_snapshot();
    assert!(s2
        .report_for(&worker_a)
        .is_some_and(|(r, _)| r.total_waiting_reqs() == 12));

    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(0), poll_at + 3 * interval);
    monitor.flush_pushed_for_test();
    let s3 = monitor.load_snapshot();
    server.abort_all();

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("mixed policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [
                    { "name": "load.queued" },
                    { "name": "sent.requests" }
                ]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("mixed auto-share admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_ab = PublishedList::new(Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        engine.reported(&s0, t0);
        drop(
            engine
                .place(&PlaceRequest::of(
                    MODEL,
                    WorkerLists::Single(list_ab.lent()),
                ))
                .expect("initial join succeeds"),
        );

        engine.reported(&s1, t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 0);

        panic_flag.store(true, SeqCst);
        engine.reported(&s2, t0 + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 1);

        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        engine.upkeep(t0 + Duration::from_secs(3));
        assert_eq!(engine.upkeep_faults(), 2);

        panic_flag.store(false, SeqCst);
        for step in 0..4 {
            let picked = engine
                .place(&PlaceRequest::of(
                    MODEL,
                    WorkerLists::Single(list_ab.lent()),
                ))
                .expect("healthy worker_b keeps pool open");
            assert_eq!(
                picked.worker.url(),
                worker_b.url(),
                "unreconciled worker_a must stay vetoed through not-overloaded on pick {step}"
            );
            drop(picked);
        }

        engine.upkeep(t0 + Duration::from_secs(4));
        assert_eq!(engine.upkeep_faults(), 2);
        for _ in 0..2 {
            let picked = engine
                .place(&PlaceRequest::of(
                    MODEL,
                    WorkerLists::Single(list_ab.lent()),
                ))
                .expect("worker_b serves while reconciled worker_a stays overloaded at queued=12");
            assert_eq!(picked.worker.url(), worker_b.url());
            drop(picked);
        }

        let mut usage = Vec::new();
        engine.admission_load_limits(|limit| usage.push((limit.workers, limit.used)));
        assert_eq!(
            usage,
            vec![(2, 12.0)],
            "recovery must reconcile worker_a's saved queued=12 report rather than leaving it isolated"
        );

        engine.reported(&s3, t0 + Duration::from_secs(5));
        let mut saw_a = false;
        for _ in 0..4 {
            let picked = engine
                .place(&PlaceRequest::of(
                    MODEL,
                    WorkerLists::Single(list_ab.lent()),
                ))
                .expect("both workers serve after low-load reconciliation");
            saw_a |= picked.worker.url() == worker_a.url();
            drop(picked);
        }
        assert!(
            saw_a,
            "worker_a must resume serving once reconciled under limit"
        );
    }
}

#[tokio::test]
async fn share_isolation_preserves_live_in_flight_hysteresis_clearing_before_recovery() {
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://if-iso-a:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("in-flight policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{
                "limit": 10,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("auto-share in-flight admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        drop(
            engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
                .expect("worker_a joins under 1 host"),
        );

        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_flag.store(true, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);

        let guards_5: Vec<_> = (0..5)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
            .collect();
        assert_eq!(worker_a.load(), 5);
        drop(guards_5);
        assert_eq!(worker_a.load(), 0);
        let guards_4: Vec<_> = (0..4)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
            .collect();
        assert_eq!(worker_a.load(), 4);

        panic_flag.store(false, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 1);

        let placed = engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
            .unwrap_or_else(|err| {
                panic!(
                    "worker_a at 4/5 after dropping 5 -> 0 -> 4 during share isolation must admit after recovery: {err:?}"
                )
            });
        assert_eq!(placed.worker.url(), worker_a.url());
        drop(placed);
        drop(guards_4);
        assert_eq!(worker_a.load(), 0);

        // Converse: 0 -> 5 -> 4 during isolation (never dropping below 50% reopen) stays overloaded.
        engine.set_hosts(NonZeroU32::new(1).expect("reset to one host"));
        engine.upkeep(t0 + Duration::from_secs(3));
        engine.set_hosts(NonZeroU32::new(2).expect("tighten back to two hosts"));
        panic_flag.store(true, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(4));
        assert_eq!(engine.upkeep_faults(), 2);

        let mut guards_5b: Vec<_> = (0..5)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
            .collect();
        guards_5b.pop();
        assert_eq!(worker_a.load(), 4);

        panic_flag.store(false, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(5));
        assert_eq!(engine.upkeep_faults(), 2);
        let held = engine.place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())));
        let Err(Unplaced::Held(ticket)) = held else {
            panic!("worker_a at 4/5 without dropping to reopen mark must stay held: {held:?}");
        };
        engine.give_up(ticket, ReleaseReason::ClientGone);
        drop(guards_5b);
    }
}

#[tokio::test]
async fn fifo_ticket_wakes_immediately_when_other_model_list_join_restates_share_isolated_worker() {
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://fifo-iso-a:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://fifo-iso-b:8000", "model-b");

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("two-model policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("fifo auto-share admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        drop(
            engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
                .expect("idle worker_a joins MODEL pool"),
        );

        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_flag.store(true, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);

        let Err(Unplaced::Held(fifo_ticket)) =
            engine.place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
        else {
            panic!("FIFO ticket must queue while sole worker_a is share-isolated");
        };
        let mut turn = pin!(engine.turn(fifo_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        // Disarm panic and join another model's list (no upkeep sweep) so Update::Join restates A.
        panic_flag.store(false, SeqCst);
        drop(
            engine
                .place(&PlaceRequest::of(
                    "model-b",
                    WorkerLists::Single(list_b.lent()),
                ))
                .expect("other model list join succeeds and restates recovered worker_a"),
        );

        assert!(
            woke.0.load(SeqCst),
            "FIFO ticket must wake immediately when another model's list join restates recovered worker_a"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let placed = engine
            .place(&PlaceRequest {
                ticket: Some(fifo_ticket),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("woken FIFO ticket places on recovered worker_a");
        assert_eq!(placed.worker.url(), worker_a.url());
        drop(placed);
    }
}

#[tokio::test]
async fn failed_rebind_prelude_after_host_share_tightening_does_not_grant_aged_ticket() {
    let url = "http://share-rebind-panic:8000";
    let worker_old = ready_worker(url, MODEL);
    let worker_new = ready_worker(url, MODEL);

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": {
                "filter": ["healthy", "not-overloaded"],
                "pick": "random",
                "sent_ttl_ms": 5_000
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("share auto policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "limit_percent": 50,
                    "starvation_threshold_ms": 100
                }
            ]
        }
    }))
    .expect("auto-share banded admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list_new = PublishedList::new(Arc::from([Arc::clone(&worker_new)]));
    let list_old = PublishedList::new(Arc::from([Arc::clone(&worker_old)]));
    let t0 = Instant::now();
    engine.set_hosts(NonZeroU32::new(1).expect("one host"));
    engine.upkeep(t0);
    assert!(!engine.awaits_hosts());

    drop(
        engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_new.lent()))
            })
            .expect("register surviving replacement list"),
    );

    for _ in 0..5 {
        let mut placement = engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_old.lent()))
            })
            .expect("first five picks fit within 1-host limit 10");
        placement.sent(Side::Single);
        drop(placement);
    }

    let Err(Unplaced::Held(aged_ticket)) = engine.place(&PlaceRequest {
        priority: 0,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list_old.lent()))
    }) else {
        panic!("50% band must hold when 5/10 active picks fill the 50% ceiling");
    };
    let mut turn = pin!(engine.turn(aged_ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    assert!(!woke.0.load(SeqCst));

    // Drop `list_old` so the next sweep prelude must rebind `held` onto `worker_new` in `list_new`.
    drop(list_old);
    engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
    on_rebind_step(|_| panic_any("simulated prelude rebind panic"));
    let t_aged = Instant::now() + Duration::from_secs(1);
    engine.upkeep(t_aged);
    assert_eq!(engine.upkeep_faults(), 1);

    assert!(
        !woke.0.load(SeqCst),
        "prelude rebind panic after share tightening must not grant aged ticket against stale free"
    );
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

    let sixth = engine.place(&PlaceRequest {
        priority: 100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list_new.lent()))
    });
    let Err(Unplaced::Held(sixth_ticket)) = sixth else {
        panic!(
            "full-band arrival must stay held while prelude-aborted share tightening is stale: {sixth:?}"
        );
    };
    engine.give_up(sixth_ticket, ReleaseReason::ClientGone);

    // Next sweep completes rebind onto `worker_new` under the 2-host limit of 5 (5/5 TTL credits).
    engine.upkeep(t_aged + Duration::from_secs(1));
    assert_eq!(engine.upkeep_faults(), 1);
    assert!(
        !woke.0.load(SeqCst),
        "5 active TTL credits still fill the reconciled 2-host limit of 5"
    );
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

    // Once the 5s TTL credits expire, the next sweep wakes the aged ticket on `worker_new`.
    engine.upkeep(t_aged + Duration::from_secs(6));
    assert!(
        woke.0.load(SeqCst),
        "expiring TTL credits open room and wake aged ticket on rebound worker"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&PlaceRequest {
            priority: 0,
            ticket: Some(aged_ticket),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_new.lent()))
        })
        .expect("woken aged ticket places on rebound worker");
    assert!(Arc::ptr_eq(&placed.worker, &worker_new));
    drop(placed);
}

#[tokio::test]
async fn clearing_share_isolated_live_overload_during_restate_does_not_deadlock() {
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://if-deadlock-a:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://if-deadlock-b:8000", MODEL);

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("in-flight deadlock policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("auto-share in-flight admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();
    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_ab = PublishedList::new(Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        drop(
            engine
                .place(&PlaceRequest::of(
                    MODEL,
                    WorkerLists::Single(list_ab.lent()),
                ))
                .expect("both workers join under 1 host"),
        );

        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_flag.store(true, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);

        let guard_b = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
        assert_eq!(worker_b.load(), 1);

        let Err(Unplaced::Held(fifo_ticket)) = engine.place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(list_ab.lent()),
        )) else {
            panic!("FIFO ticket must queue when B is full at 1/1 and A is share-isolated");
        };
        let mut turn = Box::pin(engine.turn(fifo_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        // One bare guard marks isolated A overloaded under the tightened 2-host cap of 1.
        let guard_a = WorkerLoadGuard::with_key(Arc::clone(&worker_a), None);
        assert_eq!(worker_a.load(), 1);
        let guard_slot = Arc::new(Mutex::new(Some(guard_a)));

        // Drop A's bare guard inside B's live-load read while `Admitted::kept` is locked.
        let url_b = worker_b.url().to_owned();
        let drop_slot = Arc::clone(&guard_slot);
        let rt = tokio::runtime::Handle::current();
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let _entered = rt.enter();
            let _hook = on_worker_load(move |w| {
                if w.url() == url_b {
                    let guard = drop_slot.lock().expect("guard slot").take();
                    drop(guard);
                }
            });
            engine.upkeep(t0 + Duration::from_secs(2));
            let _ = tx.send(());
        });
        let finished = rx.recv_timeout(Duration::from_secs(3)).is_ok();
        if !finished {
            // Avoid blocking test unwind on locks held by the deadlocked upkeep thread.
            std::mem::forget(turn);
            std::mem::forget(guard_b);
            panic!(
                "clearing an isolated worker's live overload mark during restate must not deadlock"
            );
        }
        handle.join().expect("upkeep thread joins");
        assert!(
            guard_slot.lock().expect("guard slot").is_none(),
            "B's live-load read must have dropped A's bare guard"
        );
        assert_eq!(worker_a.load(), 0);
        assert_eq!(engine.upkeep_faults(), 2);
        assert!(
            !woke.0.load(SeqCst),
            "clearing an isolated worker's overload mark must not wake FIFO waiter"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Once A recovers, the next sweep clears SHARE_ISOLATED and wakes the FIFO waiter.
        panic_flag.store(false, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(3));
        assert_eq!(engine.upkeep_faults(), 2);
        assert!(woke.0.load(SeqCst), "recovered A must wake FIFO waiter");
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let placed = engine
            .place(&PlaceRequest {
                ticket: Some(fifo_ticket),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_ab.lent()))
            })
            .expect("woken FIFO waiter places on recovered worker_a");
        assert_eq!(placed.worker.url(), worker_a.url());
        drop(placed);
        drop(guard_b);
    }

    // Also verify directly that clearing a live overload mark on a SHARE_ISOLATED worker of a
    // sized pool publishes neither a shared wake nor a sizing wake (`takes_owed` stays false).
    let panic_flag = Arc::new(AtomicBool::new(false));
    let isolated_worker = panicking_readiness(
        ready_worker("http://if-no-wake:8000", MODEL),
        Some(Arc::clone(&panic_flag)),
        None,
    );
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None);
    admitted.admit(
        "batch",
        (i32::MIN, 0),
        vec![rule],
        Hold {
            enforce: true,
            share: Hold::FOLLOWS,
            ..super::measure::sizing(COUNT_ONLY)
        },
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("admission");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&isolated_worker)]);
    let id = worker_id(&*isolated_worker);
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    admitted.turn(|| 1, &clock, t0);
    admitted.staffed(&limits, 0, (&list, &[id], None), None, &clock, t0);
    admitted.turn(|| 2, &clock, t0 + Duration::from_secs(1));
    panic_flag.store(true, SeqCst);
    let _ = admitted.swept(&clock, t0 + Duration::from_secs(1));
    let _ = admitted.takes_owed();
    limits.waits(true);
    let guard = WorkerLoadGuard::with_key(Arc::clone(&isolated_worker), None);
    assert_eq!(isolated_worker.load(), 1);
    let _ = admitted.takes_owed();
    drop(guard);
    assert!(
        !admitted.takes_owed(),
        "clearing live overload on a SHARE_ISOLATED worker must not publish a shared wake"
    );
}

#[tokio::test]
async fn withdrawn_report_resets_request_room_on_readiness_panic_while_preserving_independent_rules(
) {
    let (url_a, serve_empty_a, mut server) = start_loads_server(9).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-req-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-req-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();

    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s_nine = monitor.load_snapshot();
    assert!(s_nine
        .report_for(&worker_a)
        .is_some_and(|(r, _)| r.total_waiting_reqs() == 9));

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + 2 * interval).await;
    let s_withdrawn = monitor.load_snapshot();
    assert!(matches!(
        s_withdrawn.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 10,
                            "metrics": [
                                { "name": "load.queued" },
                                { "name": "request.prompt_tokens" }
                            ]
                        },
                        {
                            "limit": 5,
                            "metrics": [
                                { "name": "sent.requests" },
                                { "name": "request.prompt_tokens" }
                            ]
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("request-room policy spec");

    fn req_with<'a>(list: &'a PublishedList, tokens: &'a [u32]) -> PlaceRequest<'a> {
        PlaceRequest {
            prompt: Prompt {
                tokens: (!tokens.is_empty()).then_some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        }
    }
    let two: &[u32] = &[1; 2];
    let five: &[u32] = &[1; 5];
    let catalog = StageRegistry::builtin();

    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let t0 = Instant::now();

        engine.reported(&s_nine, t0);
        drop(
            engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
                .expect("0-token prompt fits under queued=9 with limit 10"),
        );
        assert!(
            matches!(
                engine.place(&req_with(&list_a, two)),
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "2-token prompt must be rejected while queued=9 against limit 10"
        );

        // Withdraw report and panic readiness before restate can rewrite Stated.room.
        panic_flag.store(true, SeqCst);
        engine.reported(&s_withdrawn, t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);
        panic_flag.store(false, SeqCst);

        let placed = engine.place(&req_with(&list_a, two)).unwrap_or_else(|err| {
            panic!(
                "2-token prompt must pass after report withdrawal even on readiness panic: {err:?}"
            )
        });
        assert_eq!(placed.worker.url(), worker_a.url());
        drop(placed);

        assert!(
            matches!(
                engine.place(&req_with(&list_a, five)),
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "independent sent.requests + request.prompt_tokens <= 5 rule must stay enforced"
        );

        // Full reconciliation keeps both rules consistent.
        engine.upkeep(t0 + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 1);
        drop(
            engine
                .place(&req_with(&list_a, two))
                .expect("2-token prompt still fits after reconciliation"),
        );
        assert!(
            matches!(
                engine.place(&req_with(&list_a, five)),
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "5-token prompt still rejected by independent rule after reconciliation"
        );
    }
}

#[tokio::test]
async fn deferred_observer_in_turn_does_not_grant_aged_ticket_against_previous_host_share() {
    let worker_a = ready_worker("http://turn-obs-a:8000", MODEL);
    let worker_b = ready_worker("http://turn-obs-b:8000", "model-b");

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": {
                "filter": ["healthy", "not-overloaded"],
                "pick": "random",
                "sent_ttl_ms": 5_000
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("two-model auto-share spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "limit_percent": 50,
                    "starvation_threshold_ms": 100
                }
            ]
        }
    }))
    .expect("banded auto-share admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{
                "limit": 4,
                "metrics": [
                    { "name": "candidate.in_flight" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("request-room auto-share admission b");
    spec.admissions.insert("adm_a".to_owned(), adm_a);
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
    let t0 = Instant::now();
    engine.set_hosts(NonZeroU32::new(1).expect("one host"));
    engine.upkeep(t0);
    assert!(!engine.awaits_hosts());

    for _ in 0..5 {
        let mut placement = engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("five picks fit within 1-host limit 10");
        placement.sent(Side::Single);
        drop(placement);
    }
    let Err(Unplaced::Held(aged_ticket_a)) = engine.place(&PlaceRequest {
        priority: 0,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
    }) else {
        panic!("50% band must hold when 5/10 active picks fill the 50% ceiling");
    };
    let mut turn_a = Box::pin(engine.turn(aged_ticket_a));
    let (woke_a, waker_a) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));
    assert!(!woke_a.0.load(SeqCst));

    drop(
        engine
            .place(&PlaceRequest::of(
                "model-b",
                WorkerLists::Single(list_b.lent()),
            ))
            .expect("register worker_b under 1 host"),
    );
    let guards_b: Vec<_> = (0..4)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_b), None))
        .collect();
    assert_eq!(worker_b.load(), 4);
    let Err(Unplaced::Held(ticket_b)) = engine.place(&PlaceRequest::of(
        "model-b",
        WorkerLists::Single(list_b.lent()),
    )) else {
        panic!("model-b must hold when 4/4 in-flight guards fill 1-host ceiling");
    };
    let mut turn_b = Box::pin(engine.turn(ticket_b));
    let (woke_b, waker_b) = recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(matches!(turn_b.as_mut().poll(&mut cx_b), Poll::Pending));
    assert!(!woke_b.0.load(SeqCst));

    // Wait past the 100ms starvation threshold so in_flight_wake's real clock sees aged_ticket_a as aged.
    tokio::time::sleep(Duration::from_millis(120)).await;

    let guards_slot = Arc::new(Mutex::new(guards_b));
    let drop_slot = Arc::clone(&guards_slot);
    let url_b = worker_b.url().to_owned();
    let t_turn = Instant::now();
    engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));

    let rt = tokio::runtime::Handle::current();
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let _entered = rt.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b {
                let guards = std::mem::take(&mut *drop_slot.lock().expect("guards slot"));
                drop(guards);
            }
        });
        engine.upkeep(t_turn);
        let _ = tx.send(());
    });
    let finished = rx.recv_timeout(Duration::from_secs(3)).is_ok();
    if !finished {
        std::mem::forget(turn_a);
        std::mem::forget(turn_b);
        panic!("upkeep during share tightening with nested guard drop in turn() must not deadlock");
    }
    handle.join().expect("upkeep thread joins");
    assert!(
        guards_slot.lock().expect("guards slot").is_empty(),
        "B's publish_request_room load read must have released B's guards"
    );
    assert_eq!(worker_b.load(), 0);
    assert!(
        !woke_a.0.load(SeqCst),
        "deferred observer draining in turn() must not grant A's aged ticket against previous host share"
    );
    assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));
    assert!(
        woke_b.0.load(SeqCst),
        "B's waiter must wake after sweep reconciles B's reopened room"
    );
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
    let placed_b = engine
        .place(&PlaceRequest {
            ticket: Some(ticket_b),
            ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
        })
        .expect("woken B waiter places on worker_b");
    assert_eq!(placed_b.worker.url(), worker_b.url());
    drop(placed_b);

    engine.upkeep(t_turn + Duration::from_secs(6));
    assert!(
        woke_a.0.load(SeqCst),
        "A's aged ticket must wake once 5s TTL credits expire under 2-host share"
    );
    assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
    let placed_a = engine
        .place(&PlaceRequest {
            priority: 0,
            ticket: Some(aged_ticket_a),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
        })
        .expect("woken aged ticket places on worker_a");
    assert_eq!(placed_a.worker.url(), worker_a.url());
    drop(placed_a);
}

#[tokio::test]
async fn persistent_rebind_panic_during_share_tightening_does_not_block_unrelated_auto_share_queue()
{
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": {
                "filter": ["healthy", "not-overloaded"],
                "pick": "random",
                "sent_ttl_ms": 5_000
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("two-model auto-share policy spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "limit_percent": 50,
                    "starvation_threshold_ms": 100
                }
            ]
        }
    }))
    .expect("auto-share admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("auto-share admission b");
    spec.admissions.insert("adm_a".to_owned(), adm_a);
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    for panic_bit in [PANIC_METADATA, PANIC_URL] {
        let panic_mask = Arc::new(AtomicU8::new(0));
        let url_a = "http://persist-rebind-a:8000";
        let worker_a_old = ready_worker(url_a, MODEL);
        let worker_a_new = panicking_reads(ready_worker(url_a, MODEL), Arc::clone(&panic_mask));
        let worker_b = ready_worker("http://persist-rebind-b:8000", "model-b");

        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a_new = PublishedList::new(Arc::from([Arc::clone(&worker_a_new)]));
        let list_a_old = PublishedList::new(Arc::from([Arc::clone(&worker_a_old)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        let s_b0 = queued_snapshot(&worker_b, 0, t0, false);
        engine.reported(&s_b0, t0);
        drop(
            engine
                .place(&PlaceRequest::of(
                    "model-b",
                    WorkerLists::Single(list_b.lent()),
                ))
                .expect("model-b joins under 1 host"),
        );

        drop(
            engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
                })
                .expect("register surviving replacement list"),
        );
        for _ in 0..5 {
            let mut placement = engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_old.lent()))
                })
                .expect("five picks fit within 1-host limit 10");
            placement.sent(Side::Single);
            drop(placement);
        }
        let Err(Unplaced::Held(aged_a)) = engine.place(&PlaceRequest {
            priority: 0,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_old.lent()))
        }) else {
            panic!("50% band must hold when 5/10 active picks fill the 50% ceiling");
        };
        let mut turn_a = pin!(engine.turn(aged_a));
        let (woke_a, waker_a) = recording_waker();
        let mut cx_a = Context::from_waker(&waker_a);
        assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));
        assert!(!woke_a.0.load(SeqCst));

        drop(list_a_old);
        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_mask.store(panic_bit, SeqCst);

        let t_aged = Instant::now() + Duration::from_secs(1);
        engine.upkeep(t_aged);
        assert_eq!(engine.upkeep_faults(), 1);
        assert!(
            !woke_a.0.load(SeqCst),
            "failed rebind must keep model-a aged ticket waiting"
        );
        assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));

        // Unrelated auto-share model-b reports zero load and must keep admitting.
        let s_b1 = queued_snapshot(&worker_b, 0, t_aged + Duration::from_millis(100), false);
        engine.reported(&s_b1, t_aged + Duration::from_millis(100));
        let placed_b = engine
            .place(&PlaceRequest::of(
                "model-b",
                WorkerLists::Single(list_b.lent()),
            ))
            .unwrap_or_else(|err| {
                panic!(
                    "unrelated auto-share model-b must not stay blocked by persistent rebind panic on model-a: {err:?}"
                )
            });
        assert_eq!(placed_b.worker.url(), worker_b.url());
        drop(placed_b);

        // Publication on model-a's URL must not restate departed worker_a_old or lift isolation.
        let s_a = queued_snapshot(&worker_a_old, 0, t0, false);
        engine.reported(&s_a, t_aged + Duration::from_millis(200));
        assert!(!woke_a.0.load(SeqCst));
        assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));

        // A second sweep while rebind still panics keeps model-a isolated and model-b admitting.
        engine.upkeep(t_aged + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 2);
        assert!(!woke_a.0.load(SeqCst));
        let Err(Unplaced::Held(blocked_a)) = engine.place(&PlaceRequest {
            priority: 100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
        }) else {
            panic!("model-a must remain isolated while replacement rebind keeps panicking");
        };
        engine.give_up(blocked_a, ReleaseReason::ClientGone);
        drop(
            engine
                .place(&PlaceRequest::of(
                    "model-b",
                    WorkerLists::Single(list_b.lent()),
                ))
                .expect("model-b continues admitting across repeated rebind panics"),
        );

        // Once replacement metadata/url stops panicking, rebind succeeds and TTL expiry wakes aged_a.
        panic_mask.store(0, SeqCst);
        engine.upkeep(t_aged + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 2);
        assert!(!woke_a.0.load(SeqCst));

        engine.upkeep(t_aged + Duration::from_secs(7));
        assert!(
            woke_a.0.load(SeqCst),
            "aged_a must wake once rebind succeeds and 5s TTL credits expire"
        );
        assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
        let placed_a = engine
            .place(&PlaceRequest {
                priority: 0,
                ticket: Some(aged_a),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
            })
            .expect("woken aged_a places on recovered worker_a_new");
        assert!(Arc::ptr_eq(&placed_a.worker, &worker_a_new));
        drop(placed_a);
    }
}

#[tokio::test]
async fn transient_in_flight_ceiling_crossing_inside_usage_callback_preserves_hysteresis() {
    let worker_a = ready_worker("http://usage-hysteresis-a:8000", MODEL);
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("usage hysteresis spec");
    let adm: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 5,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("in-flight hysteresis admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));

    drop(
        engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
            .expect("register worker_a observer"),
    );
    let mut guards: Vec<_> = (0..3)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
        .collect();
    assert_eq!(worker_a.load(), 3);
    drop(
        engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
            .expect("worker must be open at 3+1=4/5 without crossing ceiling"),
    );
    guards.push(WorkerLoadGuard::with_key(Arc::clone(&worker_a), None));
    assert_eq!(worker_a.load(), 4);

    let ran = Cell::new(false);
    engine.admission_load_limits(|_| {
        if !ran.replace(true) {
            let fifth = WorkerLoadGuard::with_key(Arc::clone(&worker_a), None);
            assert_eq!(worker_a.load(), 5);
            drop(fifth);
            assert_eq!(worker_a.load(), 4);
        }
    });
    assert!(ran.get(), "usage callback must have run");
    assert_eq!(worker_a.load(), 4);

    let at_four = engine.place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())));
    let Err(Unplaced::Held(ticket)) = at_four else {
        panic!(
            "worker must stay closed at 4/5 via 50% reopen hysteresis after transient 5th guard in usage callback: {at_four:?}"
        );
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    assert!(!woke.0.load(SeqCst));

    // Dropping from 4 to 3 remains above 50% of 5 (2.5); dropping to 2 reopens and wakes ticket.
    guards.pop();
    assert_eq!(worker_a.load(), 3);
    assert!(!woke.0.load(SeqCst));
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

    guards.pop();
    assert_eq!(worker_a.load(), 2);
    assert!(
        woke.0.load(SeqCst),
        "dropping to 2/5 must reopen and wake waiter"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(ticket),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("woken waiter places after crossing reopen mark"),
    );
    drop(guards);

    // Dropping guards inside the usage callback with a waiter must still defer wakes and not deadlock.
    let full_guards: Vec<_> = (0..5)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
        .collect();
    let Err(Unplaced::Held(waiter2)) =
        engine.place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
    else {
        panic!("worker at 5/5 must hold waiter2");
    };
    let mut turn2 = Box::pin(engine.turn(waiter2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(matches!(turn2.as_mut().poll(&mut cx2), Poll::Pending));
    assert!(!woke2.0.load(SeqCst));

    let slot = Arc::new(Mutex::new(full_guards));
    let drop_slot = Arc::clone(&slot);
    let rt = tokio::runtime::Handle::current();
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let _entered = rt.enter();
        engine.admission_load_limits(|_| {
            let held = std::mem::take(&mut *drop_slot.lock().expect("guard slot"));
            drop(held);
        });
        let _ = tx.send(());
    });
    let finished = rx.recv_timeout(Duration::from_secs(3)).is_ok();
    if !finished {
        std::mem::forget(turn2);
        panic!("dropping guards inside admission_load_limits with a waiter must not deadlock");
    }
    handle.join().expect("usage callback thread joins");
    assert!(
        woke2.0.load(SeqCst),
        "deferred wake after admission_load_limits unlocks must wake waiter2"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(waiter2),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("woken waiter2 places on worker_a"),
    );
}

#[tokio::test]
async fn widening_withdrawn_request_room_on_join_readiness_panic_wakes_sized_ticket() {
    struct JoinWithLoads<'a> {
        model: &'a str,
        list: &'a PublishedList,
        loads: Arc<LoadSnapshot>,
    }

    impl RequestMaker for JoinWithLoads<'_> {
        fn model(&self) -> &str {
            self.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request {
                id: b"join-with-loads",
                facts: RequestFacts {
                    model: self.model,
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            }
        }

        fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
            Some(&self.loads)
        }
    }

    impl LendsLists for JoinWithLoads<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.list.lent())
        }
    }

    let (url_a, serve_empty_a, mut server) = start_loads_server(9).await;
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker(&url_a, "poll-sized-a"),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://join-sized-wake-b:8000", "model-b");

    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "poll-sized-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();

    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s_nine = monitor.load_snapshot();
    assert!(s_nine
        .report_for(&worker_a)
        .is_some_and(|(r, _)| r.total_waiting_reqs() == 9));

    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + 2 * interval).await;
    let s_withdrawn = monitor.load_snapshot();
    assert!(matches!(
        s_withdrawn.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("two-model sized withdrawal spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
                {
                    "limit": 10,
                    "metrics": [
                        { "name": "load.queued" },
                        { "name": "request.prompt_tokens" }
                    ]
                }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": 0,
                "size": 4,
                "timeout_ms": 60_000,
                "order": "first-fit"
            }]
        }
    }))
    .expect("first-fit admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }]
        }
    }))
    .expect("admission b");
    spec.admissions.insert("adm_a".to_owned(), adm_a);
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    let two: &[u32] = &[1; 2];
    let catalog = StageRegistry::builtin().holding_requests();

    for panic_flag in [&panic_rs, &panic_st] {
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        let t0 = Instant::now();

        engine.reported(&s_nine, t0);
        let holder = engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
            .expect("0-token request fills independent sent.requests limit 1");

        let Err(Unplaced::Held(sized_ticket)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(two),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
        }) else {
            panic!("2-token first-fit request must hold while sent.requests gate is full");
        };
        let mut turn = pin!(engine.turn(sized_ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        // Release independent sent.requests gate; 2-token ticket must still wait on queued=9/10 room.
        drop(holder);
        assert!(
            !woke.0.load(SeqCst),
            "2-token ticket must remain waiting while load.queued=9 leaves only 1 token of room"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Another model's join supplies the withdrawal while worker_a's readiness panics.
        panic_flag.store(true, SeqCst);
        let join_req = JoinWithLoads {
            model: "model-b",
            list: &list_b,
            loads: Arc::clone(&s_withdrawn),
        };
        assert!(
            engine
                .decide_at(&join_req, || t0 + Duration::from_secs(1))
                .is_ok(),
            "model-b join with withdrawal snapshot must succeed"
        );
        assert_eq!(engine.upkeep_faults(), 1);

        assert!(
            woke.0.load(SeqCst),
            "widening withdrawn request room on join readiness panic must wake sized first-fit ticket"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        panic_flag.store(false, SeqCst);
        let placed = engine
            .place(&PlaceRequest {
                ticket: Some(sized_ticket),
                prompt: Prompt {
                    tokens: Some(two),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()))
            })
            .expect("woken 2-token ticket places on worker_a");
        assert_eq!(placed.worker.url(), worker_a.url());
        drop(placed);

        engine.upkeep(t0 + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 1);
    }
}

#[tokio::test]
async fn targeted_restate_skips_failed_rebind_and_keeps_departed_worker_isolated() {
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": {
            "p": {
                "filter": ["healthy", "not-overloaded"],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "adm_a" }
        ]
    }))
    .expect("targeted restate rebind policy spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 3,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": 100, "size": 4, "timeout_ms": 60_000, "can_preempt": true },
                {
                    "priority": 0,
                    "size": 4,
                    "timeout_ms": 60_000,
                    "preemptible": "before_first_byte"
                }
            ]
        }
    }))
    .expect("preemptible in-flight admission");
    spec.admissions.insert("adm_a".to_owned(), adm_a);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    for panic_bit in [PANIC_METADATA, PANIC_URL] {
        let panic_mask = Arc::new(AtomicU8::new(0));
        let url_a = "http://targeted-restate-rebind-a:8000";
        let worker_a_old = ready_worker(url_a, MODEL);
        let worker_a_new = panicking_reads(ready_worker(url_a, MODEL), Arc::clone(&panic_mask));

        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_a_new = PublishedList::new(Arc::from([Arc::clone(&worker_a_new)]));
        let list_a_old = PublishedList::new(Arc::from([Arc::clone(&worker_a_old)]));
        let t0 = Instant::now();

        // Register surviving replacement list, then rebind onto departed worker_a_old.
        drop(
            engine
                .place(&PlaceRequest {
                    priority: 100,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
                })
                .expect("register surviving replacement list"),
        );
        let mut dispatched_old = engine
            .place(&PlaceRequest {
                priority: 100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_old.lent()))
            })
            .expect("place dispatched request on departed worker_a_old")
            .kept();
        dispatched_old.sent(Side::Single);

        let (listed_old, _) = engine.preemptible(|| {
            engine
                .place(&PlaceRequest {
                    priority: 0,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_old.lent()))
                })
                .map(Placement::kept)
        });
        let listed_old = listed_old.expect("place preemptible request on departed worker_a_old");
        let worker_for_guard = Arc::clone(&listed_old.worker);
        let side = Box::new(listed_old.sides().0);
        let listed_guard = Placed::by_engine(worker_for_guard, Some(side), None).guard(None);
        let _end_listed = RequestEnd::of(&listed_guard);
        assert!(
            !_end_listed.is_empty(),
            "retaining RequestEnd ensures GuardHold::drop runs listed_guard_dropped -> restated_of"
        );
        assert_eq!(worker_a_old.load(), 1);

        // Fill replacement worker_a_new to its limit 3/3, drop old list, and fail rebind.
        let full_new_guards: Vec<_> = (0..3)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a_new), None))
            .collect();
        assert_eq!(worker_a_new.load(), 3);
        drop(list_a_old);
        panic_mask.store(panic_bit, SeqCst);

        let t1 = t0 + Duration::from_secs(1);
        engine.upkeep(t1);
        assert_eq!(engine.upkeep_faults(), 1);

        // Queue waiter while worker_a_old stays isolated by failed rebind.
        let Err(Unplaced::Held(waiter)) = engine.place(&PlaceRequest {
            priority: 100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
        }) else {
            panic!("isolated failed rebind must hold new requests");
        };
        let mut turn = pin!(engine.turn(waiter));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        assert!(!woke.0.load(SeqCst));

        // Path 1: adding a guard to dispatched_old calls restated_of_added (2/3 < 3); must keep isolation.
        let added_guard = dispatched_old.guard(None);
        assert_eq!(worker_a_old.load(), 2);
        assert!(
            !woke.0.load(SeqCst),
            "restated_of_added must not clear SHARE_ISOLATED or wake waiter while rebind_failed"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        // Path 2: dropping listed_guard calls listed_guard_dropped -> restated_of; must keep isolation.
        drop(added_guard);
        drop(listed_guard);
        assert_eq!(worker_a_old.load(), 0);
        assert!(
            !woke.0.load(SeqCst),
            "restated_of must not clear SHARE_ISOLATED or wake waiter while rebind_failed"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        let Err(Unplaced::Held(extra)) = engine.place(&PlaceRequest {
            priority: 100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
        }) else {
            panic!("departed worker must not restore queue capacity before rebind succeeds");
        };
        engine.give_up(extra, ReleaseReason::ClientGone);
        drop(_end_listed);
        drop(dispatched_old);

        // Once rebind succeeds onto full worker_a_new (3/3), waiter still waits until real load drops.
        panic_mask.store(0, SeqCst);
        engine.upkeep(t1 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);
        assert!(
            !woke.0.load(SeqCst),
            "full replacement worker_a_new at 3/3 must keep waiter held after rebind succeeds"
        );
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));

        drop(full_new_guards);
        assert!(
            woke.0.load(SeqCst),
            "waiter must wake once reconciled worker_a_new releases its in-flight load"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        let placed = engine
            .place(&PlaceRequest {
                priority: 100,
                ticket: Some(waiter),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_a_new.lent()))
            })
            .expect("woken waiter places on reconciled worker_a_new");
        assert!(Arc::ptr_eq(&placed.worker, &worker_a_new));
        drop(placed);
    }
}

#[tokio::test]
async fn judging_live_load_callback_preserves_downward_in_flight_hysteresis() {
    let worker_a = ready_worker("http://room-hyst-a:8000", "model-a");
    let worker_a_sized = ready_worker("http://room-hyst-a-sized:8000", "model-a-sized");
    let worker_b = ready_worker("http://room-hyst-b:8000", "model-b");

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-a-sized" }, "profile": "p", "admission": "adm_a_sized" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("judging hysteresis spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 5,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "candidate.in_flight" }]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("unsized hysteresis admission a");
    let adm_a_sized: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                {
                    "limit": 5,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "candidate.in_flight" }]
                },
                {
                    "limit": 10,
                    "metrics": [
                        { "name": "candidate.in_flight" },
                        { "name": "request.prompt_tokens" }
                    ]
                }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": 0,
                "size": 4,
                "timeout_ms": 60_000,
                "order": "first-fit"
            }]
        }
    }))
    .expect("sized hysteresis admission a_sized");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 5,
                "reopen_at_percent": 50,
                "metrics": [
                    { "name": "candidate.in_flight" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("request-room hysteresis admission b");
    spec.admissions.insert("adm_a".to_owned(), adm_a);
    spec.admissions
        .insert("adm_a_sized".to_owned(), adm_a_sized);
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    let list_a_sized = PublishedList::new(Arc::from([Arc::clone(&worker_a_sized)]));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));

    for (model, list) in [
        ("model-a", &list_a),
        ("model-a-sized", &list_a_sized),
        ("model-b", &list_b),
    ] {
        drop(
            engine
                .place(&PlaceRequest::of(model, WorkerLists::Single(list.lent())))
                .expect("register worker observer"),
        );
    }

    // 1) A (unsized) transitions 5 -> 2 -> 4 inside B's judging rejudged_step read.
    let guards_a = Arc::new(Mutex::new(
        (0..5)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a), None))
            .collect::<Vec<_>>(),
    ));
    assert_eq!(worker_a.load(), 5);
    let Err(Unplaced::Held(waiter_a)) = engine.place(&PlaceRequest::of(
        "model-a",
        WorkerLists::Single(list_a.lent()),
    )) else {
        panic!("worker_a at 5/5 must hold waiter_a");
    };
    let mut turn_a = Box::pin(engine.turn(waiter_a));
    let (woke_a, waker_a) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));
    assert!(!woke_a.0.load(SeqCst));

    let b_drop_1 = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
    let fired_1 = Arc::new(AtomicBool::new(false));
    let fired_1_c = Arc::clone(&fired_1);
    let guards_a_c = Arc::clone(&guards_a);
    let worker_a_c = Arc::clone(&worker_a);
    let url_b_1 = worker_b.url().to_owned();
    let rt = tokio::runtime::Handle::current();
    let (tx1, rx1) = mpsc::channel();
    let handle1 = thread::spawn(move || {
        let _entered = rt.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b_1 && !fired_1_c.swap(true, SeqCst) {
                let mut g = guards_a_c.lock().expect("guards_a");
                g.truncate(2);
                assert_eq!(worker_a_c.load(), 2);
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_a_c), None));
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_a_c), None));
                assert_eq!(worker_a_c.load(), 4);
            }
        });
        drop(b_drop_1);
        let _ = tx1.send(());
    });
    let Ok(()) = rx1.recv_timeout(Duration::from_secs(3)) else {
        std::mem::forget(turn_a);
        panic!("5 -> 2 -> 4 on worker_a inside B's judging must not deadlock");
    };
    handle1.join().expect("case 1 thread joins");
    assert!(fired_1.load(SeqCst), "B's judging load callback must run");
    assert_eq!(worker_a.load(), 4);
    assert!(
        woke_a.0.load(SeqCst),
        "5 -> 2 -> 4 inside B's judging must reopen worker_a and wake waiter_a"
    );
    assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(waiter_a),
                ..PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()))
            })
            .expect("reopened worker_a must admit waiter_a at 4/5"),
    );

    // 2) A_sized (request-room) transitions 5 -> 2 -> 4 inside B's judging read.
    let five_tokens: &[u32] = &[1; 5];
    let six_tokens: &[u32] = &[1; 6];
    let (admitted_2, lim_as, member_b) = engine.with_spec(|spec| {
        let adm = Arc::clone(spec.engine().admitted().expect("admitted"));
        let lim_as = adm.load_limits(1, "model-a-sized").expect("adm_a_sized");
        let lim_b = adm.load_limits(2, "model-b").expect("adm_b");
        let member_b = adm
            .member_of(&lim_b, 0, (worker_id(&*worker_b), 0))
            .expect("member_b");
        (adm, lim_as, member_b)
    });
    let id_as = worker_id(&*worker_a_sized);
    let guards_as = Arc::new(Mutex::new(
        (0..5)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_a_sized), None))
            .collect::<Vec<_>>(),
    ));
    assert_eq!(worker_a_sized.load(), 5);
    let Err(Unplaced::Held(waiter_as_big)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(six_tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of("model-a-sized", WorkerLists::Single(list_a_sized.lent()))
    }) else {
        panic!("worker_a_sized at 5/5 must hold 6-token waiter");
    };
    let mut turn_as_big = Box::pin(engine.turn(waiter_as_big));
    let (woke_as_big, waker_as_big) = recording_waker();
    let mut cx_as_big = Context::from_waker(&waker_as_big);
    assert!(matches!(
        turn_as_big.as_mut().poll(&mut cx_as_big),
        Poll::Pending
    ));
    let Err(Unplaced::Held(waiter_as)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(five_tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of("model-a-sized", WorkerLists::Single(list_a_sized.lent()))
    }) else {
        panic!("worker_a_sized at 5/5 must hold 5-token waiter");
    };
    let mut turn_as = Box::pin(engine.turn(waiter_as));
    let (woke_as, waker_as) = recording_waker();
    let mut cx_as = Context::from_waker(&waker_as);
    assert!(matches!(turn_as.as_mut().poll(&mut cx_as), Poll::Pending));
    assert!(!woke_as.0.load(SeqCst));

    let b_drop_2 = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
    let fired_2 = Arc::new(AtomicBool::new(false));
    let done_nested_2 = Arc::new(AtomicBool::new(false));
    let stale_mid_room = Arc::new(AtomicBool::new(false));
    let drain_ran = Arc::new(AtomicBool::new(false));
    let drain_saw_b_locked = Arc::new(AtomicBool::new(false));
    let fired_2_c = Arc::clone(&fired_2);
    let done_nested_2_c = Arc::clone(&done_nested_2);
    let stale_mid_room_c = Arc::clone(&stale_mid_room);
    let drain_ran_c = Arc::clone(&drain_ran);
    let drain_saw_b_locked_c = Arc::clone(&drain_saw_b_locked);
    let guards_as_c = Arc::clone(&guards_as);
    let worker_as_c = Arc::clone(&worker_a_sized);
    let admitted_2_c = Arc::clone(&admitted_2);
    let lim_as_c = Arc::clone(&lim_as);
    let member_b_c = Arc::clone(&member_b);
    let url_b_2 = worker_b.url().to_owned();
    let url_as_2 = worker_a_sized.url().to_owned();
    let rt2 = tokio::runtime::Handle::current();
    let (tx2, rx2) = mpsc::channel();
    let handle2 = thread::spawn(move || {
        let _entered = rt2.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b_2 && !fired_2_c.swap(true, SeqCst) {
                let mut g = guards_as_c.lock().expect("guards_as");
                g.truncate(2);
                assert_eq!(worker_as_c.load(), 2);
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_as_c), None));
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_as_c), None));
                assert_eq!(worker_as_c.load(), 4);
                let fits_six = admitted_2_c
                    .verdicts(&lim_as_c, None)
                    .for_request(6, 0)
                    .overloaded(Role::Single, (id_as, 0))
                    == Some(false);
                stale_mid_room_c.store(fits_six, SeqCst);
                done_nested_2_c.store(true, SeqCst);
            } else if w.url() == url_as_2
                && done_nested_2_c.load(SeqCst)
                && !drain_ran_c.swap(true, SeqCst)
            {
                drain_saw_b_locked_c.store(member_b_c.load.judging.is_locked(), SeqCst);
            }
        });
        drop(b_drop_2);
        let _ = tx2.send(());
    });
    let Ok(()) = rx2.recv_timeout(Duration::from_secs(3)) else {
        std::mem::forget(turn_as_big);
        std::mem::forget(turn_as);
        panic!("5 -> 2 -> 4 on worker_a_sized inside B's judging must not deadlock");
    };
    handle2.join().expect("case 2 thread joins");
    assert!(fired_2.load(SeqCst));
    assert!(
        !stale_mid_room.load(SeqCst),
        "nested stabilize inside room section must not expose transient room=8 while in_flight=4"
    );
    assert!(
        drain_ran.load(SeqCst),
        "deferred room publish for worker_a_sized must drain"
    );
    assert!(
        !drain_saw_b_locked.load(SeqCst),
        "deferred room publish must drain after outer B's judging unlocks"
    );
    assert_eq!(worker_a_sized.load(), 4);
    assert!(
        !woke_as_big.0.load(SeqCst),
        "6-token waiter must stay asleep at 4/10 request room"
    );
    assert!(matches!(
        turn_as_big.as_mut().poll(&mut cx_as_big),
        Poll::Pending
    ));
    assert!(
        woke_as.0.load(SeqCst),
        "5 -> 2 -> 4 inside B's judging must reopen worker_a_sized, refresh room, and wake 5-token waiter"
    );
    assert_eq!(turn_as.as_mut().poll(&mut cx_as), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(waiter_as),
                prompt: Prompt {
                    tokens: Some(five_tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of("model-a-sized", WorkerLists::Single(list_a_sized.lent()))
            })
            .expect("reopened worker_a_sized must admit 5-token waiter at 4/10"),
    );
    drop(turn_as_big);
    drop(guards_as.lock().expect("guards_as").drain(..));

    // 3) B itself transitions 5 -> 2 -> 4 inside B's own judging rejudged_step callback.
    let mut b_guards: Vec<_> = (0..6)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_b), None))
        .collect();
    assert_eq!(worker_b.load(), 6);
    let Err(Unplaced::Held(waiter_b)) = engine.place(&PlaceRequest::of(
        "model-b",
        WorkerLists::Single(list_b.lent()),
    )) else {
        panic!("worker_b at 6/5 must hold waiter_b");
    };
    let mut turn_b = Box::pin(engine.turn(waiter_b));
    let (woke_b, waker_b) = recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    assert!(matches!(turn_b.as_mut().poll(&mut cx_b), Poll::Pending));
    assert!(!woke_b.0.load(SeqCst));

    let sixth_b = b_guards.pop().expect("6th guard on worker_b");
    let b_slot = Arc::new(Mutex::new(b_guards));
    let b_slot_c = Arc::clone(&b_slot);
    let fired_3 = Arc::new(AtomicBool::new(false));
    let fired_3_c = Arc::clone(&fired_3);
    let worker_b_c3 = Arc::clone(&worker_b);
    let url_b_3 = worker_b.url().to_owned();
    let rt3 = tokio::runtime::Handle::current();
    let (tx3, rx3) = mpsc::channel();
    let handle3 = thread::spawn(move || {
        let _entered = rt3.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b_3 && !fired_3_c.swap(true, SeqCst) {
                let mut g = b_slot_c.lock().expect("b_slot");
                g.truncate(2);
                assert_eq!(worker_b_c3.load(), 2);
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_b_c3), None));
                g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_b_c3), None));
                assert_eq!(worker_b_c3.load(), 4);
            }
        });
        drop(sixth_b);
        let _ = tx3.send(());
    });
    let Ok(()) = rx3.recv_timeout(Duration::from_secs(3)) else {
        std::mem::forget(turn_b);
        panic!("5 -> 2 -> 4 on worker_b inside its own judging must not deadlock");
    };
    handle3.join().expect("case 3 thread joins");
    assert!(fired_3.load(SeqCst));
    assert_eq!(worker_b.load(), 4);
    assert!(
        woke_b.0.load(SeqCst),
        "5 -> 2 -> 4 inside B's own judging must reopen worker_b and wake waiter_b"
    );
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&PlaceRequest {
                ticket: Some(waiter_b),
                ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
            })
            .expect("reopened worker_b must admit waiter_b at 4/5"),
    );

    // 4) Converse: upward 4 -> 5 -> 4 on A inside B's judging still latches hysteresis at 4/5.
    guards_a.lock().expect("guards_a").clear();
    assert_eq!(worker_a.load(), 0);
    {
        let mut g = guards_a.lock().expect("guards_a");
        for _ in 0..4 {
            g.push(WorkerLoadGuard::with_key(Arc::clone(&worker_a), None));
        }
    }
    assert_eq!(worker_a.load(), 4);
    b_slot.lock().expect("b_slot").clear();
    assert_eq!(worker_b.load(), 0);

    let b_drop_4 = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
    let fired_4 = Arc::new(AtomicBool::new(false));
    let fired_4_c = Arc::clone(&fired_4);
    let worker_a_c4 = Arc::clone(&worker_a);
    let url_b_4 = worker_b.url().to_owned();
    let rt4 = tokio::runtime::Handle::current();
    let (tx4, rx4) = mpsc::channel();
    let handle4 = thread::spawn(move || {
        let _entered = rt4.enter();
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b_4 && !fired_4_c.swap(true, SeqCst) {
                let fifth = WorkerLoadGuard::with_key(Arc::clone(&worker_a_c4), None);
                assert_eq!(worker_a_c4.load(), 5);
                drop(fifth);
                assert_eq!(worker_a_c4.load(), 4);
            }
        });
        drop(b_drop_4);
        let _ = tx4.send(());
    });
    assert!(
        rx4.recv_timeout(Duration::from_secs(3)).is_ok(),
        "4 -> 5 -> 4 on worker_a inside B's judging must not deadlock"
    );
    handle4.join().expect("case 4 thread joins");
    assert!(fired_4.load(SeqCst));
    assert_eq!(worker_a.load(), 4);
    let Err(Unplaced::Held(closed_a)) = engine.place(&PlaceRequest::of(
        "model-a",
        WorkerLists::Single(list_a.lent()),
    )) else {
        panic!("upward 4 -> 5 -> 4 inside B's judging must leave worker_a closed at 4/5");
    };
    engine.give_up(closed_a, ReleaseReason::ClientGone);
    guards_a.lock().expect("guards_a").clear();
}

#[tokio::test]
async fn reactivating_parked_booking_preserves_share_isolation_until_restate() {
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "batch" }
        ]
    }))
    .expect("reactivation isolation policy spec");
    let adm: Admission = serde_json::from_value(json!({
        "share": "auto",
        "load_limits": {
            "single": [
                {
                    "limit": 10,
                    "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }]
                },
                { "limit": 100, "metrics": [{ "name": "load.queued" }] },
                { "limit": 100, "metrics": [{ "name": "load.queued" }] },
                { "limit": 100, "metrics": [{ "name": "load.queued" }] },
                { "limit": 100, "metrics": [{ "name": "load.queued" }] },
                { "limit": 100, "metrics": [{ "name": "load.queued" }] }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("six report-reading rules auto-share admission");
    spec.admissions.insert("batch".to_owned(), adm);

    let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
    let panic_rs = Arc::new(AtomicBool::new(false));
    let panic_st = Arc::new(AtomicBool::new(false));
    let worker_a = panicking_readiness(
        ready_worker("http://react-iso-a:8000", MODEL),
        Some(Arc::clone(&panic_rs)),
        Some(Arc::clone(&panic_st)),
    );
    let worker_b = ready_worker("http://react-iso-b:8000", MODEL);
    let workers_ab: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]);

    for panic_flag in [&panic_rs, &panic_st] {
        panic_flag.store(false, SeqCst);
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let list_1 = PublishedList::new(Arc::clone(&workers_ab));
        let t0 = Instant::now();
        engine.set_hosts(NonZeroU32::new(1).expect("one host"));
        engine.upkeep(t0);
        assert!(!engine.awaits_hosts());

        let mut rep_a = one_rank_load_reqs_only(0, 0.0, 0.0);
        rep_a.sampled_at = Some(t0);
        rep_a.loads[0].sampled_at = Some(t0);
        let mut rep_b = one_rank_load_reqs_only(0, 0.0, 0.0);
        rep_b.sampled_at = Some(t0);
        rep_b.loads[0].sampled_at = Some(t0);
        let s0 = LoadSnapshot::from_loads_for_test(vec![
            (worker_a.url().to_owned(), rep_a),
            (worker_b.url().to_owned(), rep_b),
        ]);
        engine.reported(&s0, t0);

        let mut bookings_a = Vec::new();
        for _ in 0..10 {
            if bookings_a.len() == 5 {
                break;
            }
            let placed = engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_1.lent())))
                .expect("initial booking under 1 host")
                .kept();
            if placed.worker.url() == worker_a.url() {
                bookings_a.push(placed);
            } else {
                drop(placed);
            }
        }
        assert_eq!(
            bookings_a.len(),
            5,
            "two-worker round-robin setup must retain five bookings on worker_a within 10 attempts"
        );

        // Tighten 1 -> 2 hosts while A's readiness panics (sets SHARE_ISOLATED, clears share_tightened).
        engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
        panic_flag.store(true, SeqCst);
        engine.upkeep(t0 + Duration::from_secs(1));
        assert_eq!(engine.upkeep_faults(), 1);

        // Expire list_1 across a sweep while keeping workers_ab and bookings_a alive so A's Since parks.
        drop(list_1);
        engine.upkeep(t0 + Duration::from_secs(2));
        assert_eq!(engine.upkeep_faults(), 1);

        // Republish the same worker array while A's readiness still fails (reactivates A's parked Since).
        let list_2 = PublishedList::new(Arc::clone(&workers_ab));
        match engine.place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_2.lent()))) {
            Ok(placed) => {
                assert_eq!(
                    placed.worker.url(),
                    worker_b.url(),
                    "reactivated worker_a must stay SHARE_ISOLATED on join while readiness fails"
                );
                drop(placed);
            }
            Err(Unplaced::Refused(DecisionRefused::Faulted)) => {}
            Err(other) => panic!("unexpected placement outcome during reactivation: {other:?}"),
        }
        assert_eq!(engine.upkeep_faults(), 2);

        panic_flag.store(false, SeqCst);
        for pick in 0..4 {
            let placed = engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_2.lent())))
                .expect("healthy peer worker_b keeps pool open");
            assert_eq!(
                placed.worker.url(),
                worker_b.url(),
                "reactivated worker_a must stay SHARE_ISOLATED on pick {pick} until a restate succeeds"
            );
            drop(placed);
        }

        // After readiness recovers, a successful sweep reconciles A at 5/5 and clears SHARE_ISOLATED.
        engine.upkeep(t0 + Duration::from_secs(3));
        assert_eq!(engine.upkeep_faults(), 2);
        let mut usage = Vec::new();
        engine.admission_load_limits(|limit| usage.push((limit.workers, limit.used)));
        assert_eq!(
            usage[0],
            (2, 5.0),
            "successful sweep must reconcile reactivated worker_a at 5/5 under 2 hosts"
        );
        for _ in 0..2 {
            let placed = engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_2.lent())))
                .expect("worker_b serves while reconciled worker_a is at 5/5");
            assert_eq!(placed.worker.url(), worker_b.url());
            drop(placed);
        }

        bookings_a.clear();
        let mut saw_a = false;
        for _ in 0..4 {
            let placed = engine
                .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_2.lent())))
                .expect("both workers serve after reconciled worker_a releases its bookings");
            saw_a |= placed.worker.url() == worker_a.url();
            drop(placed);
        }
        assert!(
            saw_a,
            "worker_a must admit again after a successful restate clears SHARE_ISOLATED"
        );
    }
}

#[test]
fn unrelated_worker_id_sharing_object_does_not_clear_rebind_failed() {
    let id11 = WorkerId(11);
    let id12 = WorkerId(12);
    let id_prefill = WorkerId(1);

    for panic_bit in [PANIC_METADATA, PANIC_URL] {
        for recover_b in [true, false] {
            let mut admitted = Admitted::new(2);
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let mut rule_a = load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                1.0,
                Some(&tally),
            );
            rule_a.role = "decode";
            rule_a.pool = 1;
            let hold_a = Hold {
                enforce: true,
                ..COUNT_ONLY
            };
            admitted.admit("model-a", (i32::MIN, -1), vec![rule_a], hold_a, [0]);

            let rule_b_p = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
            let mut rule_b_d = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
            rule_b_d.role = "decode";
            rule_b_d.pool = 1;
            admitted.admit(
                "model-b",
                (i32::MIN, -1),
                vec![rule_b_p, rule_b_d],
                COUNT_ONLY,
                [1],
            );

            let limits_a = admitted.load_limits(0, "model-a").expect("model-a");
            let limits_b = admitted.load_limits(1, "model-b").expect("model-b");
            let (clock, now) = (DecisionClock::new(), Instant::now());

            let panic_mask = Arc::new(AtomicU8::new(0));
            let worker_a = ready_worker("http://rebind-key-a:8000", "model-a");
            let worker_b = panicking_reads(
                ready_worker("http://rebind-key-b:8000", "model-a"),
                Arc::clone(&panic_mask),
            );
            let worker_p = ready_worker("http://rebind-key-p:8000", "model-b");

            let mut rep_a = one_rank_load_reqs_only(0, 0.0, 0.0);
            rep_a.sampled_at = Some(now);
            rep_a.loads[0].sampled_at = Some(now);
            let mut rep_b = one_rank_load_reqs_only(1, 0.0, 0.0);
            rep_b.sampled_at = Some(now);
            rep_b.loads[0].sampled_at = Some(now);
            let snap = LoadSnapshot::from_loads_for_test(vec![
                (worker_a.url().to_owned(), rep_a),
                (worker_b.url().to_owned(), rep_b),
            ]);
            admitted.reported(&snap, &clock, now);

            // Register surviving replacement B at decode ID 11, then bind old idle A at decode ID 11.
            let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
            admitted.staffed(
                &limits_a,
                1,
                (&list_b, &[id11], None),
                Some(&snap),
                &clock,
                now,
            );
            let list_a_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
            admitted.staffed(
                &limits_a,
                1,
                (&list_a_old, &[id11], None),
                Some(&snap),
                &clock,
                now,
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(false)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 1);

            // Drop A's list and fail rebinding ID 11 from A to B.
            drop(list_a_old);
            panic_mask.store(panic_bit, SeqCst);
            let (_deferred, faults) = admitted.swept(&clock, now + Duration::from_secs(1));
            assert_eq!(faults, 1);
            assert!(
                admitted
                    .kept
                    .lock()
                    .workers
                    .get(&(id11, 0))
                    .expect("id11")
                    .rebind_failed
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 0);

            // Join another model's fresh pair naming object A under unrelated ID 12.
            if recover_b {
                panic_mask.store(0, SeqCst);
            }
            let list_pair_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_p)]);
            let list_pair_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
            let mut deferred = DeferredDrops::default();
            let (_woke, join_faults) = admitted.staffed_into_pools(
                &limits_b,
                &[
                    Some((0, (&list_pair_p, None, &[id_prefill], None, 0))),
                    Some((1, (&list_pair_d, None, &[id12], None, 0))),
                ],
                Some(&snap),
                (&clock, now + Duration::from_secs(2)),
                &mut deferred,
                (|_| true, |_| {}),
            );
            let kept = admitted.kept.lock();
            let held11 = kept.workers.get(&(id11, 0)).expect("id11 stays tracked");
            if recover_b {
                assert_eq!(join_faults, 0);
                assert!(
                    held11.holds(&worker_b),
                    "unrelated ID 12 sharing object A must not block rebinding ID 11 to recovered B"
                );
                assert!(!held11.rebind_failed);
            } else {
                assert_eq!(join_faults, 1);
                assert!(
                    held11.rebind_failed,
                    "unrelated ID 12 sharing object A must not clear rebind_failed for ID 11"
                );
            }
            drop(kept);
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true),
                "unrelated ID 12 must not restore idle A's capacity for decode ID 11"
            );
            assert_eq!(
                limits_a.pools[1].free[0].load(SeqCst),
                0,
                "decode pool for ID 11 must stay closed rather than restoring idle A's free slot"
            );
            drop((list_pair_p, list_pair_d, list_b));
        }
    }
}

#[test]
fn partially_recovered_rebind_preserves_share_isolation_until_restate() {
    let id_peer = WorkerId(10);
    let id11 = WorkerId(11);
    let id12 = WorkerId(12);
    let id_prefill = WorkerId(1);

    for rebind_panic in [PANIC_METADATA, PANIC_URL] {
        for panic_status in [false, true] {
            let mut admitted = Admitted::new(2);
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let mut rules_a = Vec::with_capacity(6);
            let mut first_rule = load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                1.0,
                Some(&tally),
            );
            first_rule.role = "decode";
            first_rule.pool = 1;
            rules_a.push(first_rule);
            for index in 1..6 {
                let mut rule = load_limit(&[(QUEUED, 1.0)], 100.0, None);
                rule.role = "decode";
                rule.pool = 1;
                rule.index = index;
                rules_a.push(rule);
            }
            let hold_a = Hold {
                enforce: true,
                ..COUNT_ONLY
            };
            admitted.admit("model-a", (i32::MIN, -1), rules_a, hold_a, [0]);

            let rule_b_p = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
            let mut rule_b_d = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
            rule_b_d.role = "decode";
            rule_b_d.pool = 1;
            admitted.admit(
                "model-b",
                (i32::MIN, -1),
                vec![rule_b_p, rule_b_d],
                COUNT_ONLY,
                [1],
            );

            let limits_a = admitted.load_limits(0, "model-a").expect("model-a");
            let limits_b = admitted.load_limits(1, "model-b").expect("model-b");
            let (clock, now) = (DecisionClock::new(), Instant::now());

            let panic_mask = Arc::new(AtomicU8::new(0));
            let panic_rs = Arc::new(AtomicBool::new(false));
            let panic_st = Arc::new(AtomicBool::new(false));
            let ready_flag = if panic_status { &panic_st } else { &panic_rs };
            let worker_a = ready_worker("http://partial-rebind-a:8000", "model-a");
            let worker_b = panicking_reads(
                panicking_readiness(
                    ready_worker("http://partial-rebind-b:8000", "model-a"),
                    Some(Arc::clone(&panic_rs)),
                    Some(Arc::clone(&panic_st)),
                ),
                Arc::clone(&panic_mask),
            );
            let worker_c = panicking_readiness(
                ready_worker("http://partial-rebind-c:8000", "model-a"),
                Some(Arc::clone(&panic_rs)),
                Some(Arc::clone(&panic_st)),
            );
            let worker_peer = ready_worker("http://partial-rebind-peer:8000", "model-a");
            let worker_p = ready_worker("http://partial-rebind-p:8000", "model-b");

            let stamp = |queued: i32, at: Instant| {
                let mut rep = one_rank_load_reqs_only(queued, 0.0, 0.0);
                rep.sampled_at = Some(at);
                rep.loads[0].sampled_at = Some(at);
                rep
            };
            let snap_full = LoadSnapshot::from_loads_for_test(vec![
                (worker_a.url().to_owned(), stamp(1, now)),
                (worker_b.url().to_owned(), stamp(1, now)),
                (worker_c.url().to_owned(), stamp(1, now)),
                (worker_peer.url().to_owned(), stamp(0, now)),
            ]);
            admitted.reported(&snap_full, &clock, now);

            let list_b_peer: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&worker_b), Arc::clone(&worker_peer)]);
            admitted.staffed(
                &limits_a,
                1,
                (&list_b_peer, &[id11, id_peer], None),
                Some(&snap_full),
                &clock,
                now,
            );
            let list_a_peer: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_peer)]);
            admitted.staffed(
                &limits_a,
                1,
                (&list_a_peer, &[id11, id_peer], None),
                Some(&snap_full),
                &clock,
                now,
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true)
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id_peer, 0)),
                Some(false)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 1);

            drop(list_a_peer);
            panic_mask.store(rebind_panic, SeqCst);
            let (_deferred, faults) = admitted.swept(&clock, now + Duration::from_secs(1));
            assert_eq!(faults, 1);
            assert!(
                admitted
                    .kept
                    .lock()
                    .workers
                    .get(&(id11, 0))
                    .expect("id11")
                    .rebind_failed
            );

            // B's metadata/URL recovers while its readiness read still panics during the join pass.
            panic_mask.store(0, SeqCst);
            ready_flag.store(true, SeqCst);
            let list_pair_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_p)]);
            let list_pair_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
            let mut deferred = DeferredDrops::default();
            let (_woke, join_faults) = admitted.staffed_into_pools(
                &limits_b,
                &[
                    Some((0, (&list_pair_p, None, &[id_prefill], None, 0))),
                    Some((1, (&list_pair_d, None, &[id12], None, 0))),
                ],
                Some(&snap_full),
                (&clock, now + Duration::from_secs(2)),
                &mut deferred,
                (|_| true, |_| {}),
            );
            assert_eq!(join_faults, 1);
            // Once readiness recovers before reconciliation, B must stay vetoed under all 6 report rules.
            ready_flag.store(false, SeqCst);
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true),
                "partially recovered B must stay SHARE_ISOLATED before its first successful restate"
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id_peer, 0)),
                Some(false)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 1);
            assert_eq!(
                admitted.valid_through.load(Relaxed),
                u64::MAX,
                "parked replacement B must not leak a zero deadline onto Admitted::valid_through"
            );
            {
                let kept = admitted.kept.lock();
                let held11 = kept.workers.get(&(id11, 0)).expect("id11 stays tracked");
                assert!(held11.holds(&worker_b));
                assert!(!held11.rebind_failed);
                assert_eq!(held11.valid_through, u64::MAX);
                assert_ne!(
                    held11.of[0].since.load.over.load(SeqCst) & SHARE_ISOLATED,
                    0,
                    "incoming replacement binding must keep SHARE_ISOLATED until first restate succeeds"
                );
            }

            admitted.refresh(
                &clock,
                now + Duration::from_secs(2) + Duration::from_millis(1),
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true),
                "refresh while parked must not expose unstated B"
            );
            {
                let kept = admitted.kept.lock();
                let held11 = kept.workers.get(&(id11, 0)).expect("id11 stays tracked");
                assert_ne!(
                    held11.of[0].since.load.over.load(SeqCst) & SHARE_ISOLATED,
                    0,
                    "refresh while parked must keep SHARE_ISOLATED set before sweep"
                );
            }

            // Rebind ID 11 a second time from isolated B (rebind_failed == false) onto failing C.
            ready_flag.store(true, SeqCst);
            let list_c_peer: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&worker_c), Arc::clone(&worker_peer)]);
            let mut deferred_c = DeferredDrops::default();
            let (_woke_c, rebind_c_faults) = admitted.staffed_into_pools(
                &limits_a,
                &[Some((1, (&list_c_peer, None, &[id11, id_peer], None, 0)))],
                Some(&snap_full),
                (&clock, now + Duration::from_secs(3)),
                &mut deferred_c,
                (|_| true, |_| {}),
            );
            assert_eq!(rebind_c_faults, 1);
            ready_flag.store(false, SeqCst);
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true),
                "second rebind onto unstated C from SHARE_ISOLATED B must stay vetoed until restate"
            );
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id_peer, 0)),
                Some(false)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 1);
            assert_eq!(
                admitted.valid_through.load(Relaxed),
                u64::MAX,
                "parked second replacement C must not leak a zero deadline"
            );
            {
                let kept = admitted.kept.lock();
                let held11 = kept.workers.get(&(id11, 0)).expect("id11 stays tracked");
                assert!(held11.holds(&worker_c));
                assert!(!held11.rebind_failed);
                assert_eq!(held11.valid_through, u64::MAX);
                assert_ne!(
                    held11.of[0].since.load.over.load(SeqCst) & SHARE_ISOLATED,
                    0,
                    "second rebind onto C must carry SHARE_ISOLATED from isolated B"
                );
            }

            admitted.refresh(
                &clock,
                now + Duration::from_secs(3) + Duration::from_millis(1),
            );
            {
                let kept = admitted.kept.lock();
                let held11 = kept.workers.get(&(id11, 0)).expect("id11 stays tracked");
                assert_ne!(
                    held11.of[0].since.load.over.load(SeqCst) & SHARE_ISOLATED,
                    0,
                    "refresh while parked must keep SHARE_ISOLATED set on C before sweep"
                );
            }

            // A successful sweep reconciles full C, clearing SHARE_ISOLATED while keeping the real veto.
            let (_deferred, sweep_faults) = admitted.swept(&clock, now + Duration::from_secs(4));
            assert_eq!(sweep_faults, 0);
            {
                let kept = admitted.kept.lock();
                let held11 = kept.workers.get(&(id11, 0)).expect("id11");
                assert!(held11.holds(&worker_c));
                assert_eq!(
                    held11.of[0].since.load.over.load(SeqCst) & SHARE_ISOLATED,
                    0,
                    "successful restate must clear SHARE_ISOLATED on replacement C"
                );
            }
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(true)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 1);

            // Once C's load drops below its limit, C admits normally.
            let t5 = now + Duration::from_secs(5);
            let snap_idle = LoadSnapshot::from_loads_for_test(vec![
                (worker_c.url().to_owned(), stamp(0, t5)),
                (worker_peer.url().to_owned(), stamp(0, t5)),
            ]);
            admitted.reported(&snap_idle, &clock, t5);
            assert_eq!(
                admitted
                    .verdicts(&limits_a, None)
                    .overloaded(Role::Decode, (id11, 0)),
                Some(false)
            );
            assert_eq!(limits_a.pools[1].free[0].load(SeqCst), 2);
            drop((list_pair_p, list_pair_d, list_b_peer, list_c_peer));
        }
    }
}

#[test]
fn departed_empty_bindings_skip_replacement_search() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        MODEL,
        (i32::MIN, -1),
        vec![queued_and_sent(10.0)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("model-a");
    let (clock, now) = (DecisionClock::new(), Instant::now());

    let workers_obj: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| ready_worker(&format!("http://disjoint-id-{i}:8000"), MODEL))
        .collect();
    let old_ids: Vec<WorkerId> = (1..=8).map(WorkerId).collect();
    let new_ids: Vec<WorkerId> = (101..=108).map(WorkerId).collect();

    let list_old: Arc<[Arc<dyn Worker>]> = Arc::from(workers_obj.clone());
    admitted.staffed(&limits, 0, (&list_old, &old_ids, None), None, &clock, now);
    drop(list_old);

    let list_new: Arc<[Arc<dyn Worker>]> = Arc::from(workers_obj);
    let scans = rebind_scans(|| {
        admitted.staffed(
            &limits,
            0,
            (&list_new, &new_ids, None),
            None,
            &clock,
            now + Duration::from_secs(1),
        );
    });
    assert_eq!(
        scans, 0,
        "departed empty bindings must skip alive replacement search on disjoint-ID reassignment"
    );
    {
        let kept = admitted.kept.lock();
        for &id in &old_ids {
            assert!(!kept.workers.contains_key(&(id, 0)));
        }
        for &id in &new_ids {
            assert!(kept.workers.contains_key(&(id, 0)));
        }
    }

    // A still-standing binding whose object expired must still scan alive and rebind at its ID.
    let id_rebind = WorkerId(200);
    let worker_rep = ready_worker("http://still-standing-rep:8000", MODEL);
    let worker_orig = ready_worker("http://still-standing-orig:8000", MODEL);
    let list_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_rep)]);
    let list_orig: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_orig)]);
    admitted.staffed(
        &limits,
        0,
        (&list_rep, &[id_rebind], None),
        None,
        &clock,
        now + Duration::from_secs(2),
    );
    admitted.staffed(
        &limits,
        0,
        (&list_orig, &[id_rebind], None),
        None,
        &clock,
        now + Duration::from_secs(2),
    );
    drop(list_orig);
    let standing_scans = rebind_scans(|| {
        let (_deferred, faults) = admitted.swept(&clock, now + Duration::from_secs(3));
        assert_eq!(faults, 0);
    });
    assert!(
        standing_scans >= 1,
        "still-standing binding must scan alive to rebind to its surviving replacement"
    );
    assert!(admitted
        .kept
        .lock()
        .workers
        .get(&(id_rebind, 0))
        .expect("rebound id")
        .holds(&worker_rep));
    drop((list_new, list_rep));
}

#[tokio::test]
async fn same_member_reentrant_guard_drops_do_not_clobber_fresh_request_room() {
    let worker_b = ready_worker("http://case-a-room-b:8000", MODEL);
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("case A spec");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                {
                    "limit": 10,
                    "metrics": [
                        { "name": "candidate.in_flight" },
                        { "name": "request.prompt_tokens" }
                    ]
                },
                {
                    "limit": 6,
                    "metrics": [{ "name": "candidate.in_flight" }]
                }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": 0,
                "size": 4,
                "timeout_ms": 60_000,
                "order": "first-fit"
            }]
        }
    }))
    .expect("case A admission");
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    let engine = counting_hosted(&spec);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
    drop(
        engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent())))
            .expect("register worker_b observer"),
    );

    let mut guards: Vec<_> = (0..5)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&worker_b), None))
        .collect();
    assert_eq!(worker_b.load(), 5);

    let eight_tokens: &[u32] = &[1; 8];
    let (admitted, lim_b) = engine.with_spec(|spec| {
        let adm = Arc::clone(spec.engine().admitted().expect("admitted"));
        let lim_b = adm.load_limits(0, MODEL).expect("adm_b");
        (adm, lim_b)
    });
    let id_b = worker_id(&*worker_b);
    assert_eq!(
        admitted
            .verdicts(&lim_b, None)
            .for_request(8, 0)
            .overloaded(Role::Single, (id_b, 0)),
        Some(true),
        "8 tokens must not fit while worker_b is at 5/10"
    );
    assert!(
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(eight_tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
            })
            .is_err(),
        "worker_b at 5/10 must not place an 8-token request"
    );

    let fifth = guards.pop().expect("5th guard");
    let guards = Arc::new(Mutex::new(guards));
    let guards_c = Arc::clone(&guards);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let url_b = worker_b.url().to_owned();
    let rt = tokio::runtime::Handle::current();
    let handle = thread::spawn(move || {
        let _entered = rt.enter();
        let _hook = on_worker_load(move |w| {
            // Rule 0 already read 4 (local room = 6.0); drop 4 -> 1 during rule 1's load read.
            if w.url() == url_b && calls_c.fetch_add(1, SeqCst) + 1 == 2 {
                guards_c.lock().expect("guards").truncate(1);
            }
        });
        drop(fifth);
    });
    handle.join().expect("case A thread joins");

    assert!(
        calls.load(SeqCst) >= 2,
        "both rules must read worker_b load"
    );
    assert_eq!(worker_b.load(), 1);
    assert_eq!(
        admitted
            .verdicts(&lim_b, None)
            .for_request(8, 0)
            .overloaded(Role::Single, (id_b, 0)),
        Some(false),
        "re-entrant guard drops on B must not let outer stabilize clobber room=9 back to 6"
    );
    drop(
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(eight_tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()))
            })
            .expect("8-token request must place at 1/10 after deferred room publish"),
    );
    guards.lock().expect("guards").clear();
}

#[tokio::test]
async fn nested_publish_request_room_inside_room_section_defers_without_waiting_on_peer_judging() {
    let worker_a = ready_worker("http://defer-pub-a:8000", "model-a");
    let worker_b = ready_worker("http://defer-pub-b:8000", "model-b");
    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("defer-publish spec");
    let adm: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [
                    { "name": "candidate.in_flight" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }
    }))
    .expect("request-room admission");
    spec.admissions.insert("adm_a".to_owned(), adm.clone());
    spec.admissions.insert("adm_b".to_owned(), adm);

    let engine = counting_hosted(&spec);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
    for (model, list) in [("model-a", &list_a), ("model-b", &list_b)] {
        drop(
            engine
                .place(&PlaceRequest::of(model, WorkerLists::Single(list.lent())))
                .expect("register worker observer"),
        );
    }

    // Thread 2 holds A's `judging` inside A.stabilize() while A.in_flight == 0 (below near = 10).
    let a_guard_t2 = WorkerLoadGuard::with_key(Arc::clone(&worker_a), None);
    let (a_locked_tx, a_locked_rx) = mpsc::channel();
    let (release_a_tx, release_a_rx) = mpsc::channel();
    let url_a = worker_a.url().to_owned();
    let rt_t2 = tokio::runtime::Handle::current();
    let t2 = thread::spawn(move || {
        let _entered = rt_t2.enter();
        let fired = AtomicBool::new(false);
        let _hook = on_worker_load(move |w| {
            if w.url() == url_a && !fired.swap(true, SeqCst) {
                let _ = a_locked_tx.send(());
                let _ = release_a_rx.recv_timeout(Duration::from_secs(5));
            }
        });
        drop(a_guard_t2);
    });
    a_locked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("thread 2 must acquire A's judging");

    let member_b = engine.with_spec(|spec| {
        let adm = spec.engine().admitted().expect("admitted");
        let lim_b = adm.load_limits(1, "model-b").expect("adm_b");
        adm.member_of(&lim_b, 0, (worker_id(&*worker_b), 0))
            .expect("member_b")
    });
    let in_b_load = Arc::new(AtomicBool::new(false));
    let waited_in_b_load = Arc::new(AtomicBool::new(false));
    let fired_b = Arc::new(AtomicBool::new(false));
    let in_b_load_w = Arc::clone(&in_b_load);
    let waited_w = Arc::clone(&waited_in_b_load);
    let release_a_tx_w = release_a_tx.clone();
    let in_b_load_b = Arc::clone(&in_b_load);
    let fired_b_c = Arc::clone(&fired_b);
    let worker_a_c = Arc::clone(&worker_a);
    let url_b = worker_b.url().to_owned();
    let rt_t1 = tokio::runtime::Handle::current();
    let t1 = thread::spawn(move || {
        let _entered = rt_t1.enter();
        interleaved::at_the_wait(move || {
            if in_b_load_w.load(SeqCst) {
                waited_w.store(true, SeqCst);
            }
            let _ = release_a_tx_w.send(());
        });
        let held_a = Arc::new(Mutex::new(None));
        let held_a_c = Arc::clone(&held_a);
        let _hook = on_worker_load(move |w| {
            if w.url() == url_b
                && member_b.load.judging.is_owned_by_current_thread()
                && !fired_b_c.swap(true, SeqCst)
            {
                in_b_load_b.store(true, SeqCst);
                *held_a_c.lock().expect("held_a") =
                    Some(WorkerLoadGuard::with_key(Arc::clone(&worker_a_c), None));
                in_b_load_b.store(false, SeqCst);
                let _ = release_a_tx.send(());
            }
        });
        let b_guard = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
        drop(_hook);
        interleaved::clear_the_wait();
        drop(held_a.lock().expect("held_a").take());
        drop(b_guard);
    });
    t1.join().expect("thread 1 joins");
    t2.join().expect("thread 2 joins");

    assert!(
        fired_b.load(SeqCst),
        "B's publish_request_room must read B's load"
    );
    assert!(
        !waited_in_b_load.load(SeqCst),
        "nested publish_request_room inside room section must defer instead of waiting on peer judging"
    );
}

#[tokio::test]
async fn live_load_callback_under_unsized_judging_defers_wake_without_deadlocking_kept() {
    let (url_a, serve_empty_a, mut server) = start_loads_server(0).await;
    let worker_a = without_runtime_state(ready_worker(&url_a, "model-a"));
    let worker_b = ready_worker("http://unsized-wake-b:8000", "model-b");
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let group_a = WorkerGroupKey {
        model_id: "model-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(15);
    let poll_at = Instant::now();
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at).await;
    let s0 = monitor.load_snapshot();
    serve_empty_a.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group_a, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker_a),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("unsized wake-defer spec");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [
                { "limit": 5, "metrics": [{ "name": "load.queued" }] },
                { "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }
            ]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("unsized admission a");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("unsized admission b");
    spec.admissions.insert("adm_a".to_owned(), adm_a);
    spec.admissions.insert("adm_b".to_owned(), adm_b);

    for test_crossed in [false, true] {
        let engine = counting_hosted(&spec);
        let list_a: &'static PublishedList =
            Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
                &worker_a,
            )]))));
        let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
        drop(
            engine
                .place(&PlaceRequest::of(
                    "model-b",
                    WorkerLists::Single(list_b.lent()),
                ))
                .expect("register worker_b observer"),
        );
        let placed_a = engine
            .place(&PlaceRequest::of(
                "model-a",
                WorkerLists::Single(list_a.lent()),
            ))
            .expect("first placement on unobservable worker_a");
        let t0 = Instant::now();
        engine.reported(&s0, t0);

        let Err(Unplaced::Held(waiter_a)) = engine.place(&PlaceRequest::of(
            "model-a",
            WorkerLists::Single(list_a.lent()),
        )) else {
            panic!("model-a must hold waiter so tickets.reported refreshes unobservable A");
        };
        let mut turn_a = Box::pin(engine.turn(waiter_a));
        let (_woke_a, waker_a) = recording_waker();
        let mut cx_a = Context::from_waker(&waker_a);
        assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));

        let guard_b = WorkerLoadGuard::with_key(Arc::clone(&worker_b), None);
        let Err(Unplaced::Held(waiter_b)) = engine.place(&PlaceRequest::of(
            "model-b",
            WorkerLists::Single(list_b.lent()),
        )) else {
            panic!("model-b must hold waiter while worker_b is at 1/1");
        };
        let mut turn_b = Box::pin(engine.turn(waiter_b));
        let (woke_b, waker_b) = recording_waker();
        let mut cx_b = Context::from_waker(&waker_b);
        assert!(matches!(turn_b.as_mut().poll(&mut cx_b), Poll::Pending));

        let (admitted, member_a) = engine.with_spec(|spec| {
            let adm = Arc::clone(spec.engine().admitted().expect("admitted"));
            let lim_a = adm.load_limits(0, "model-a").expect("adm_a");
            let member_a = adm
                .member_of(&lim_a, 0, (worker_id(&*worker_a), 0))
                .expect("member_a");
            (adm, member_a)
        });
        let id_a = worker_id(&*worker_a);
        let (keep_placed_a, unbook_a) = if test_crossed {
            (Some(placed_a), None)
        } else {
            (None, Some(placed_a))
        };

        let deadlock_detected = Arc::new(AtomicBool::new(false));
        let recheck_ran = Arc::new(AtomicBool::new(false));
        let withdrawal_waited = Arc::new(AtomicBool::new(false));
        let fired = Arc::new(AtomicBool::new(false));
        let deadlock_c = Arc::clone(&deadlock_detected);
        let recheck_c = Arc::clone(&recheck_ran);
        let recheck_t2 = Arc::clone(&recheck_ran);
        let waited_c = Arc::clone(&withdrawal_waited);
        let fired_c = Arc::clone(&fired);
        let member_a_r = Arc::clone(&member_a);
        let member_a_w = Arc::clone(&member_a);
        let s1_c = Arc::clone(&s1);
        let url_a_c = worker_a.url().to_owned();
        let rt = tokio::runtime::Handle::current();
        let rt_t2 = rt.clone();
        let t1 = Instant::now();
        let handle = thread::spawn(move || {
            let _entered = rt.enter();
            at_the_unobservable_recheck(move |kept_locked| {
                recheck_c.store(true, SeqCst);
                if kept_locked && member_a_r.load.judging.is_owned_by_current_thread() {
                    deadlock_c.store(true, SeqCst);
                    panic_any("wake tried to lock kept while unsized A's judging was held");
                }
            });
            let guard_b_slot = Mutex::new(Some(guard_b));
            let withdrawal_handle: Arc<Mutex<Option<thread::JoinHandle<()>>>> =
                Arc::new(Mutex::new(None));
            let withdrawal_handle_c = Arc::clone(&withdrawal_handle);
            let _hook = on_worker_load(move |w| {
                if w.url() == url_a_c
                    && member_a_w.load.judging.is_owned_by_current_thread()
                    && !fired_c.swap(true, SeqCst)
                {
                    let s1_w = Arc::clone(&s1_c);
                    let recheck_w = Arc::clone(&recheck_t2);
                    let rt_w = rt_t2.clone();
                    let (waited, t2) = interleaved::beside(move || {
                        let _entered = rt_w.enter();
                        at_the_unobservable_recheck(move |_| {
                            recheck_w.store(true, SeqCst);
                        });
                        engine.reported(&s1_w, t1);
                    });
                    waited_c.store(waited, SeqCst);
                    *withdrawal_handle_c.lock().expect("t2") = Some(t2);
                    drop(guard_b_slot.lock().expect("guard_b").take());
                }
            });
            if test_crossed {
                let _ = admitted.judge_in_flight_for((id_a, 0));
            } else {
                drop(unbook_a);
            }
            let t2 = withdrawal_handle.lock().expect("t2").take();
            if let Some(t2) = t2 {
                t2.join().expect("withdrawal thread completes");
            }
        });
        handle.join().expect("judgment thread completes");
        drop(keep_placed_a);

        let kind = if test_crossed { "crossed" } else { "stabilize" };
        assert!(
            fired.load(SeqCst),
            "{kind}: A's load hook must run under judging"
        );
        assert!(
            withdrawal_waited.load(SeqCst),
            "{kind}: concurrent withdrawal must hold kept and wait on A's judging"
        );
        assert!(
            recheck_ran.load(SeqCst),
            "{kind}: B's wake must reach recheck_unobservable_in_flight"
        );
        assert!(
            !deadlock_detected.load(SeqCst),
            "{kind}: wake callback must be deferred until unsized A's judging unlocks"
        );
        assert!(
            woke_b.0.load(SeqCst),
            "{kind}: deferred wake must still wake model-b waiter after judging unlocks"
        );
        assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));
        engine.give_up(waiter_a, ReleaseReason::ClientGone);
        engine.give_up(waiter_b, ReleaseReason::ClientGone);
    }
}

#[tokio::test]
async fn report_withdrawal_serializes_with_crossing_so_fresh_sample_is_not_falsely_vetoed() {
    let (url, serve_empty, mut server) = start_loads_server(8).await;
    let worker = ready_worker(&url, MODEL);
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
    serve_empty.store(true, SeqCst);
    poll_group_once_for_test(&monitor, &group, interval, poll_at + interval).await;
    let s1 = monitor.load_snapshot();
    assert!(matches!(
        s1.update_for(&worker),
        Some(LoadUpdate::Withdrawn(_))
    ));
    server.abort_all();

    let mut admitted = Admitted::new(1);
    let rule_in_flight = LoadLimitRule {
        index: 0,
        reopen: 50,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let rule_queued_plus_in_flight = LoadLimitRule {
        index: 1,
        reopen: 50,
        ..load_limit(&[(QUEUED, 1.0), (CostTerm::InFlight, 1.0)], 10.0, None)
    };
    admitted.admit(
        "withdraw-cross",
        (i32::MIN, -1),
        vec![rule_in_flight, rule_queued_plus_in_flight],
        Hold {
            enforce: true,
            ..COUNT_ONLY
        },
        [0],
    );
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("withdraw-cross");
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t0 + Duration::from_secs(2);
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert_eq!(overloaded(&admitted, &lim, id), Some(false));

    let member = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    let guard2_slot: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
    let withdrawal_thread: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let withdrawal_waited = Arc::new(AtomicBool::new(false));
    let hook_ran = Arc::new(AtomicBool::new(false));

    let admitted_c = Arc::clone(&admitted);
    let s1_c = Arc::clone(&s1);
    let member_c = Arc::clone(&member);
    let worker_c = Arc::clone(&worker);
    let guard2_c = Arc::clone(&guard2_slot);
    let thread_c = Arc::clone(&withdrawal_thread);
    let waited_c = Arc::clone(&withdrawal_waited);
    let hook_ran_c = Arc::clone(&hook_ran);
    interleaved::at_the_second_rule(move || {
        hook_ran_c.store(true, SeqCst);
        let clock_w = DecisionClock::new();
        let (waited, t_w) = interleaved::beside(move || {
            admitted_c.reported(&s1_c, &clock_w, t1);
        });
        waited_c.store(waited, SeqCst);
        *thread_c.lock().expect("t_w") = Some(t_w);
        // If withdrawal already published UNREPORTED before taking judging, open guard 2 now
        // (causally after observing the withdrawal) so crossed_in reads it against stale queued=8.
        if member_c.load.over.load(SeqCst) & UNREPORTED != 0 {
            *guard2_c.lock().expect("guard2") =
                Some(WorkerLoadGuard::with_key(Arc::clone(&worker_c), None));
        }
    });

    let guard1 = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    let t_w = withdrawal_thread
        .lock()
        .expect("t_w")
        .take()
        .expect("crossing hook must spawn withdrawal");
    t_w.join().expect("withdrawal completes");
    assert!(hook_ran.load(SeqCst));
    assert!(
        withdrawal_waited.load(SeqCst),
        "report_forgotten must wait on judging before publishing UNREPORTED"
    );
    if guard2_slot.lock().expect("guard2").is_none() {
        *guard2_slot.lock().expect("guard2") =
            Some(WorkerLoadGuard::with_key(Arc::clone(&worker), None));
    }
    drop(guard1);
    drop(guard2_slot.lock().expect("guard2").take());
    assert_eq!(worker.load(), 0);

    let mut fresh = one_rank_load_reqs_only(7, 0.0, 0.0);
    fresh.sampled_at = Some(t2);
    fresh.loads[0].sampled_at = Some(t2);
    let s2 = LoadSnapshot::from_loads_for_test([(worker.url().to_owned(), fresh)].into());
    admitted.reported(&s2, &clock, t2);
    assert_eq!(
        overloaded(&admitted, &lim, id),
        Some(false),
        "fresh 7/10 sample after withdrawal must not inherit a false overload mark from stale queued=8"
    );
}

#[tokio::test]
async fn unwind_during_reported_and_hear_no_report_publish_pass_local_owed_on_unlock() {
    // Part A: worker A reopens (setting pass-local owed), then worker B panics uncaught in
    // restate so reported() unwinds; OwedOnUnlock must publish owes.0 so admitted_loads wakes A.
    let worker_a = ready_worker("http://owed-unlock-a:8000", "model-a");
    let worker_b = ready_worker("http://owed-unlock-b:8000", "model-b");
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(6), t0);
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker_a, 0, &PlainQueuedSample(0), t1);
    monitor.flush_pushed_for_test();
    monitor.apply_pushed_load(&worker_b, 0, &PlainQueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let changed: Vec<&str> = s1
        .changed_since(s0.cursor())
        .expect("incremental replay window")
        .collect();
    assert_eq!(changed, vec![worker_a.url(), worker_b.url()]);

    let mut spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "random" }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "p", "admission": "adm_a" },
            { "match": { "model": "model-b" }, "profile": "p", "admission": "adm_b" }
        ]
    }))
    .expect("owed-unlock spec");
    let adm: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 5,
                "metrics": [
                    { "name": "load.queued" },
                    { "name": "sent.requests" }
                ]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }]
        }
    }))
    .expect("queued admission");
    spec.admissions.insert("adm_a".to_owned(), adm.clone());
    spec.admissions.insert("adm_b".to_owned(), adm);

    let engine = counting_hosted(&spec);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&worker_b)]));
    for (model, list) in [("model-a", &list_a), ("model-b", &list_b)] {
        if let Err(Unplaced::Held(seed)) =
            engine.place(&PlaceRequest::of(model, WorkerLists::Single(list.lent())))
        {
            engine.give_up(seed, ReleaseReason::ClientGone);
        }
    }
    engine.reported(&s0, t0);
    let Err(Unplaced::Held(waiter_a)) = engine.place(&PlaceRequest::of(
        "model-a",
        WorkerLists::Single(list_a.lent()),
    )) else {
        panic!("worker_a at queued=6/5 must hold waiter_a");
    };
    let mut turn_a = Box::pin(engine.turn(waiter_a));
    let (woke_a, waker_a) = recording_waker();
    let mut cx_a = Context::from_waker(&waker_a);
    assert!(matches!(turn_a.as_mut().poll(&mut cx_a), Poll::Pending));

    // Panic on the second look step (worker B) after worker A already set pass-local owed = true.
    let second_look_panicked = Arc::new(AtomicBool::new(false));
    let second_look_c = Arc::clone(&second_look_panicked);
    look::at_the_look(move || {
        look::at_the_look(move || {
            second_look_c.store(true, SeqCst);
            panic_any("simulated uncaught restate panic on second worker");
        });
    });
    engine.reported(&s1, t1);
    look::clear_the_look();
    assert!(
        second_look_panicked.load(SeqCst),
        "second worker must trigger unwind"
    );
    assert!(
        woke_a.0.load(SeqCst),
        "OwedOnUnlock must publish pass-local owed on unwind so waiter_a wakes"
    );
    assert_eq!(turn_a.as_mut().poll(&mut cx_a), Poll::Ready(Turn::Now));
    engine.give_up(waiter_a, ReleaseReason::ClientGone);

    // Part B: hear_no_report() widens a report-reading request room on a pool with a local rule
    // and relies on OwedOnUnlock to publish owed after kept unlocks.
    let mut admitted = Admitted::new(1);
    let report_room_rule = LoadLimitRule {
        index: 0,
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..load_limit(&[(QUEUED, 1.0), (CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let local_rule = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)
    };
    admitted.admit(
        "hear-no-report-owed",
        (i32::MIN, -1),
        vec![report_room_rule, local_rule],
        Hold {
            enforce: true,
            ..super::measure::sizing(COUNT_ONLY)
        },
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("hear-no-report-owed");
    let worker_c = ready_worker("http://owed-unlock-c:8000", MODEL);
    let id_c = worker_id(&*worker_c);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_c)]);
    let clock = DecisionClock::new();
    let t_c = Instant::now();
    let mut sample = one_rank_load_reqs_only(6, 0.0, 0.0);
    sample.sampled_at = Some(t_c);
    sample.loads[0].sampled_at = Some(t_c);
    let snap_c = LoadSnapshot::from_loads_for_test([(worker_c.url().to_owned(), sample)].into());
    admitted.staffed(
        &lim,
        0,
        (&list_c, &[id_c], None),
        Some(&snap_c),
        &clock,
        t_c,
    );
    admitted.reported(&snap_c, &clock, t_c);
    let _ = admitted.takes_owed();
    lim.waits(true);
    admitted.hear_no_report();
    assert!(
        admitted.takes_owed(),
        "hear_no_report widening a request room with waiters must publish owed on unlock"
    );
}
