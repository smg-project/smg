//! Panic isolation for `Worker::url`, `routing_state`, `status`, and `metadata` during
//! admission report read and restate passes.

use std::{
    cell::RefCell,
    io,
    panic::{catch_unwind, panic_any, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicBool, AtomicU8, AtomicUsize,
            Ordering::{Acquire, SeqCst},
        },
        mpsc, Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use axum::{routing::get, Json, Router};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    test_support::{
        no_health_check, panicking_reads, panicking_reads_with, ready_worker,
        without_runtime_state, LoadReaders, WorkerMonitor, WorkerRegistry, PANIC_METADATA,
        PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_URL,
    },
    worker::{
        LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerStatus, WorkerType,
    },
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{
    expiring_queued_rule, load_limit, load_panics::on_worker_load, look, measure::sizing,
    queued_and_sent, worker_id, Admitted, DecisionClock, Hold, IncrementalSink, LoadLimitRule,
    LoadLimits, OwnLimit, Part, QueuedSample, Role, Target, WorkerId, WorkerVerdict, COUNT_ONLY,
    DECODES, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::{
        decision::Pair,
        framework::admission::{
            booked::{Key as BookingKey, Measure, Under},
            edges, DeferredDrops, RequestTerms, NOT_READY,
        },
    },
    load::signals::SignalColumn,
    stages::cost_terms::{CostTerm, LoadField},
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        Placed,
    },
};

const RUNNING: CostTerm = CostTerm::Load(LoadField::Running);

fn url_of(place: usize) -> String {
    format!("http://worker-{place}:8000")
}

fn panicking_worker(place: usize, window: Option<u16>, mask: Arc<AtomicU8>) -> Arc<dyn Worker> {
    let mut builder = <BasicWorkerBuilder>::new(url_of(place))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    if let Some(window) = window {
        builder = builder.label("max_running_requests", window.to_string());
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    panicking_reads(Arc::new(worker), mask)
}

fn queued_snapshot(entries: &[(usize, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = entries.iter().map(|&(place, queued)| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        (url_of(place), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

fn expiring_queued_and_sent(admitted: &mut Admitted, bound: f64) -> LoadLimitRule {
    let expiring = expiring_queued_rule(admitted, bound);
    LoadLimitRule {
        signals: expiring.signals,
        ..queued_and_sent(bound)
    }
}

fn running_snapshot(entries: &[(usize, i32, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = entries.iter().map(|&(place, running, window)| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].num_running_reqs = running;
        report.loads[0].max_running_requests = window;
        (url_of(place), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

fn assert_restating_even(
    admitted: &Admitted,
    limits: &Arc<LoadLimits>,
    pool: usize,
    ids: &[WorkerId],
) {
    for &id in ids {
        let member = admitted
            .member_of(limits, pool, (id, 0))
            .expect("worker stands in pool");
        assert_eq!(
            member.load.restating.load(SeqCst) & 1,
            0,
            "restating turn must stay balanced for {id:?}"
        );
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn url_panic_in_read_still_restates_other_worker_and_publishes_latch() {
    for panicker in [0_usize, 1] {
        let other = 1 - panicker;
        let registry = Arc::new(WorkerRegistry::new());
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|at| {
                let w = panicking_reads(ready_worker(&url_of(at), MODEL), Arc::clone(&masks[at]));
                assert!(registry.register(Arc::clone(&w)).is_some());
                w
            })
            .collect();
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        for w in &workers {
            monitor.apply_pushed_load(w, 0, &QueuedSample(10), t0);
        }
        monitor.flush_pushed_for_test();
        let initial = monitor.load_snapshot();

        let mut admitted = Admitted::new(2);
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "joiner",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [1],
        );
        let limits0 = admitted.load_limits(0, MODEL).expect("batch");
        let limits1 = admitted.load_limits(1, MODEL).expect("joiner");
        let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
        let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
        admitted.staffed(
            &limits0,
            0,
            (&list, &*ids, None),
            Some(&initial),
            &clock,
            t0,
        );
        admitted.reported(&initial, &clock, t0);
        assert!(!limits0.open(), "both workers start overloaded");

        // Incremental publication: build snapshot before arming url() panic.
        let t1 = t0 + Duration::from_millis(50);
        monitor.apply_pushed_load(&workers[panicker], 0, &QueuedSample(10), t1);
        monitor.apply_pushed_load(&workers[other], 0, &QueuedSample(0), t1);
        monitor.flush_pushed_for_test();
        let inc = monitor.load_snapshot();

        masks[panicker].store(PANIC_URL, SeqCst);
        assert_eq!(
            admitted.reported(&inc, &clock, t1),
            1,
            "panicker={panicker}: incremental publication must count one fault"
        );
        let verdicts = admitted.verdicts(&limits0, Some(-100));
        assert_eq!(
            verdicts.overloaded(Role::Single, (ids[other], 0)),
            Some(false),
            "panicker={panicker}: incremental publication must still restate other worker"
        );
        assert!(limits0.open(), "panicker={panicker}: latch must publish");
        assert_restating_even(&admitted, &limits0, 0, &ids);

        // Full-walk publication (no delta history): other worker closes again.
        let t2 = t1 + Duration::from_millis(50);
        let full = queued_snapshot(&[(panicker, 10), (other, 10)], t2);
        assert_eq!(
            admitted.reported(&full, &clock, t2),
            1,
            "panicker={panicker}: full-walk publication must count one fault"
        );
        let verdicts = admitted.verdicts(&limits0, Some(-100));
        assert_eq!(
            verdicts.overloaded(Role::Single, (ids[other], 0)),
            Some(true),
            "panicker={panicker}: full-walk publication must still restate other worker"
        );
        assert!(!limits0.open(), "panicker={panicker}: latch must close");
        assert_restating_even(&admitted, &limits0, 0, &ids);

        // Join pass (Update::Join): a new list joins with `other` while `panicker` is held.
        let t3 = t2 + Duration::from_millis(50);
        let other_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[other])]);
        let other_ids = [ids[other]];
        let join_snap = queued_snapshot(&[(panicker, 10), (other, 0)], t3);
        let mut join_deferred = DeferredDrops::default();
        assert_eq!(
            admitted
                .staffed_into(
                    &limits1,
                    0,
                    (&other_list, &other_ids, None),
                    Some(&join_snap),
                    (&clock, t3),
                    &mut join_deferred,
                )
                .1,
            1,
            "panicker={panicker}: join pass must count one fault"
        );
        drop(join_deferred);
        assert_eq!(
            admitted
                .verdicts(&limits0, Some(-100))
                .overloaded(Role::Single, (ids[other], 0)),
            Some(false),
            "panicker={panicker}: join pass must restate other worker in existing limits"
        );
        assert!(
            limits0.open(),
            "panicker={panicker}: existing latch must publish"
        );
        assert!(
            limits1.open(),
            "panicker={panicker}: joining latch must publish"
        );
        assert_restating_even(&admitted, &limits0, 0, &ids);
        masks[panicker].store(0, SeqCst);
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn routing_state_and_status_panics_still_restate_other_worker_across_passes() {
    for panic_bit in [PANIC_ROUTING_STATE, PANIC_STATUS] {
        for panicker in [0_usize, 1] {
            let other = 1 - panicker;
            let registry = Arc::new(WorkerRegistry::new());
            let masks = [
                Arc::new(AtomicU8::new(0)),
                Arc::new(AtomicU8::new(0)),
                Arc::new(AtomicU8::new(0)),
            ];
            let workers: Vec<Arc<dyn Worker>> = (0..3)
                .map(|at| {
                    let w =
                        panicking_reads(ready_worker(&url_of(at), MODEL), Arc::clone(&masks[at]));
                    assert!(registry.register(Arc::clone(&w)).is_some());
                    w
                })
                .collect();
            let monitor = Arc::new(WorkerMonitor::with_sink(
                registry,
                Arc::new(IncrementalSink),
                60,
                false,
                false,
            ));
            let clock = DecisionClock::new();
            let t0 = Instant::now();
            for w in &workers[..2] {
                monitor.apply_pushed_load(w, 0, &QueuedSample(10), t0);
            }
            monitor.flush_pushed_for_test();
            let initial = monitor.load_snapshot();

            let mut admitted = Admitted::new(1);
            let rule = expiring_queued_and_sent(&mut admitted, 5.0);
            admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
            let load_limits = admitted.load_limits(0, MODEL).expect("batch");
            let list: Arc<[Arc<dyn Worker>]> = workers[..2].to_vec().into();
            let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
            admitted.staffed(
                &load_limits,
                0,
                (&list, &*ids, None),
                Some(&initial),
                &clock,
                t0,
            );
            admitted.reported(&initial, &clock, t0);
            assert!(!load_limits.open());

            // Separate report-only admission (`!reads_sends && !reads_window`) exercises `Held::readiness_changed`.
            let mut report_only = Admitted::new(1);
            report_only.admit(
                "report_only",
                (i32::MIN, -1),
                vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
                COUNT_ONLY,
                [0],
            );
            let ro_limits = report_only.load_limits(0, MODEL).expect("report_only");
            report_only.staffed(
                &ro_limits,
                0,
                (&list, &*ids, None),
                Some(&initial),
                &clock,
                t0,
            );

            // Build publication snapshot before arming status() panic (`apply_pushed_load` reads status).
            let t1 = t0 + Duration::from_millis(50);
            monitor.apply_pushed_load(&workers[panicker], 0, &QueuedSample(10), t1);
            monitor.apply_pushed_load(&workers[other], 0, &QueuedSample(0), t1);
            monitor.flush_pushed_for_test();
            let inc1 = monitor.load_snapshot();

            if panic_bit == PANIC_STATUS {
                workers[panicker].set_status(WorkerStatus::NotReady);
            }
            masks[panicker].store(panic_bit, SeqCst);

            // Publication pass (`Held::restate` -> `object_stated`).
            assert_eq!(admitted.reported(&inc1, &clock, t1), 1);
            assert_eq!(
                admitted
                    .verdicts(&load_limits, Some(-100))
                    .overloaded(Role::Single, (ids[other], 0)),
                Some(false),
                "bit={panic_bit} panicker={panicker}: publication must restate other worker"
            );
            assert!(load_limits.open(), "latch must open on publication");
            assert_restating_even(&admitted, &load_limits, 0, &ids);

            // Report-only sweep (`Held::readiness_changed` -> `object_stated`).
            workers[other].set_status(WorkerStatus::NotReady);
            let t2 = t1 + Duration::from_secs(1);
            assert_eq!(report_only.swept(&clock, t2).1, 1);
            let ro_other = report_only
                .member_of(&ro_limits, 0, (ids[other], 0))
                .expect("other member");
            assert_ne!(
                ro_other.load.over.load(SeqCst) & NOT_READY,
                0,
                "bit={panic_bit} panicker={panicker}: report-only sweep must mark other NotReady"
            );
            workers[other].set_status(WorkerStatus::Ready);
            let t3 = t2 + Duration::from_secs(1);
            assert_eq!(report_only.swept(&clock, t3).1, 1);
            assert_eq!(
                ro_other.load.over.load(SeqCst) & NOT_READY,
                0,
                "bit={panic_bit} panicker={panicker}: report-only sweep must clear other NotReady"
            );
            assert_restating_even(&report_only, &ro_limits, 0, &ids);

            // Expired-report incremental pass: clear retry first, then arm immediately before
            // the post-expiry publication so the panic genuinely fires inside `restate_expired`.
            masks[panicker].store(0, SeqCst);
            workers[panicker].set_status(WorkerStatus::Ready);
            let t4 = t3 + Duration::from_millis(50);
            monitor.apply_pushed_load(&workers[panicker], 0, &QueuedSample(10), t4);
            monitor.apply_pushed_load(&workers[other], 0, &QueuedSample(10), t4);
            monitor.flush_pushed_for_test();
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4), 0);
            assert!(!load_limits.open(), "both workers overloaded at t4");
            let mut before_exp = Vec::new();
            admitted.uses(|u| before_exp.push((u.used, u.workers)));
            assert_eq!(before_exp, [(20.0, 2)]);

            let t_exp = t4 + MAX_AGE + Duration::from_secs(1);
            monitor.apply_pushed_load(&workers[2], 0, &QueuedSample(0), t_exp);
            monitor.flush_pushed_for_test();
            let post_exp = monitor.load_snapshot();
            if panic_bit == PANIC_STATUS {
                workers[panicker].set_status(WorkerStatus::NotReady);
            }
            masks[panicker].store(panic_bit, SeqCst);
            assert_eq!(
                admitted.reported(&post_exp, &clock, t_exp),
                1,
                "bit={panic_bit} panicker={panicker}: restate_expired panic must count one fault"
            );
            let mut counted = Vec::new();
            admitted.uses(|u| counted.push((u.used, u.workers)));
            assert_eq!(
                counted,
                [(0.0, 0)],
                "bit={panic_bit} panicker={panicker}: both expired reports must uncount in restate_expired"
            );
            assert!(
                !load_limits.open(),
                "bit={panic_bit} panicker={panicker}: expired overloaded panicker must stay closed"
            );
            assert_restating_even(&admitted, &load_limits, 0, &ids);

            // Request-side refresh stays on the fast path once panicker is parked in retry.
            assert_eq!(
                admitted.refresh(&clock, t_exp + Duration::from_secs(1)),
                (false, 0)
            );
            assert_restating_even(&admitted, &load_limits, 0, &ids);
            masks[panicker].store(0, SeqCst);
            workers[panicker].set_status(WorkerStatus::Ready);
            assert_eq!(admitted.swept(&clock, t_exp + Duration::from_secs(2)).1, 0);
            let mut after_heal = Vec::new();
            admitted.uses(|u| after_heal.push((u.used, u.workers)));
            assert_eq!(after_heal, [(0.0, 0)]);
        }
    }
}

#[test]
fn metadata_panic_in_running_window_still_restates_other_worker_and_publishes_latch() {
    for panicker in [0_usize, 1] {
        let other = 1 - panicker;
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
            panicking_worker(0, Some(4), Arc::clone(&masks[0])),
            panicking_worker(1, Some(4), Arc::clone(&masks[1])),
        ]);
        let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
        let mut admitted = Admitted::new(2);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let window_rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(
                &[(RUNNING, 1.0), (CostTerm::SentRequests, 1.0)],
                1.0,
                Some(&tally),
            )
        };
        admitted.admit(
            "windowed",
            (i32::MIN, -1),
            vec![window_rule],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "plain",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [1],
        );
        let limits_w = admitted.load_limits(0, MODEL).expect("windowed");
        let limits_p = admitted.load_limits(1, MODEL).expect("plain");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let initial = running_snapshot(&[(0, 4, 0), (1, 4, 0)], t0);
        admitted.staffed(
            &limits_w,
            0,
            (&workers, &*ids, None),
            Some(&initial),
            &clock,
            t0,
        );
        admitted.staffed(
            &limits_p,
            0,
            (&workers, &*ids, None),
            Some(&initial),
            &clock,
            t0,
        );
        assert!(!limits_w.open());
        assert!(limits_p.open());

        masks[panicker].store(PANIC_METADATA, SeqCst);

        // Publication pass: `running_window` falls back to `worker.metadata()` when max_running == 0.
        let t1 = t0 + Duration::from_secs(1);
        let next = running_snapshot(&[(panicker, 4, 0), (other, 1, 0)], t1);
        assert_eq!(admitted.reported(&next, &clock, t1), 1);
        assert_eq!(
            admitted
                .verdicts(&limits_w, Some(-100))
                .overloaded(Role::Single, (ids[other], 0)),
            Some(false),
            "panicker={panicker}: metadata() panic must not stop restating other worker"
        );
        assert!(limits_w.open(), "panicker={panicker}: latch must open");
        assert_restating_even(&admitted, &limits_w, 0, &ids);
        assert_restating_even(&admitted, &limits_p, 0, &ids);

        // Sweep pass: other worker readiness change still restates and publishes latch.
        workers[other].set_status(WorkerStatus::NotReady);
        assert_eq!(admitted.swept(&clock, t1 + Duration::from_secs(1)).1, 1);
        assert!(
            !limits_w.open(),
            "sweep must close latch when other goes NotReady"
        );
        workers[other].set_status(WorkerStatus::Ready);
        assert_eq!(admitted.swept(&clock, t1 + Duration::from_secs(2)).1, 1);
        assert!(
            limits_w.open(),
            "sweep must reopen latch when other returns Ready"
        );
        assert_restating_even(&admitted, &limits_w, 0, &ids);
        assert_restating_even(&admitted, &limits_p, 0, &ids);
        masks[panicker].store(0, SeqCst);
    }
}

#[test]
fn url_panic_in_missing_window_warning_still_restates_other_worker_and_publishes_latch() {
    for panicker in [0_usize, 1] {
        let other = 1 - panicker;
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let mut workers_vec = Vec::with_capacity(2);
        for (at, mask) in masks.iter().enumerate() {
            let window = (at != panicker).then_some(4);
            let w = panicking_worker(at, window, Arc::clone(mask));
            // Keep both NotReady during join so `member.warned` stays clear and `other` changes on refresh.
            w.set_status(WorkerStatus::NotReady);
            workers_vec.push(w);
        }
        let workers: Arc<[Arc<dyn Worker>]> = workers_vec.into();
        let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
        let mut admitted = Admitted::new(1);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
        };
        admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let load_limits = admitted.load_limits(0, MODEL).expect("batch");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        admitted.staffed(&load_limits, 0, (&workers, &*ids, None), None, &clock, t0);
        assert!(!load_limits.open(), "both workers start NotReady");

        // Mark both Ready and force refresh (`valid_through = 0`) so refresh hits ONLY `warn_of_no_window`.
        workers[panicker].set_status(WorkerStatus::Ready);
        workers[other].set_status(WorkerStatus::Ready);
        admitted.hear_no_report();
        masks[panicker].store(PANIC_URL, SeqCst);

        let t1 = t0 + Duration::from_secs(1);
        assert_eq!(admitted.refresh(&clock, t1).1, 1);
        let other_member = admitted
            .member_of(&load_limits, 0, (ids[other], 0))
            .expect("other member");
        assert_eq!(
            other_member.load.over.load(SeqCst) & NOT_READY,
            0,
            "panicker={panicker}: url() panic in warn_of_no_window must still restate other worker"
        );
        assert!(
            load_limits.open(),
            "panicker={panicker}: url() panic in warn_of_no_window must still publish latch"
        );
        assert_restating_even(&admitted, &load_limits, 0, &ids);

        // Sweep pass (`warn_of_no_window`): other worker still restates.
        workers[other].set_status(WorkerStatus::NotReady);
        let t2 = t1 + Duration::from_secs(1);
        assert_eq!(admitted.swept(&clock, t2).1, 1);
        assert_ne!(
            other_member.load.over.load(SeqCst) & NOT_READY,
            0,
            "panicker={panicker}: sweep must still mark other worker NotReady"
        );
        assert_restating_even(&admitted, &load_limits, 0, &ids);
        masks[panicker].store(0, SeqCst);
    }
}

#[test]
fn restate_panic_in_restated_of_still_restates_decode_and_publishes_latch() {
    for panic_bit in [PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_METADATA] {
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let prefill = panicking_worker(0, Some(2), Arc::clone(&masks[0]));
        let decode = panicking_worker(1, Some(2), Arc::clone(&masks[1]));
        let prefill_list: Arc<[Arc<dyn Worker>]> = if panic_bit == PANIC_STATUS {
            let backup = panicking_worker(2, Some(2), Arc::new(AtomicU8::new(0)));
            Arc::from([Arc::clone(&prefill), backup])
        } else {
            Arc::from([Arc::clone(&prefill)])
        };
        let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let prefill_ids: Vec<WorkerId> = prefill_list.iter().map(|w| worker_id(&**w)).collect();
        let decode_ids = [worker_id(&*decode)];

        let mut admitted = Admitted::new(1);
        let tally_p = Arc::new(DispatchCredit::new(SentSettings::default()));
        let tally_d = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule_p = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally_p))
        };
        let rule_d = LoadLimitRule {
            role: "decode",
            index: 0,
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally_d))
        };
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![rule_p, rule_d],
            COUNT_ONLY,
            [0],
        );
        let load_limits = admitted.load_limits(0, MODEL).expect("batch");
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        admitted.staffed(
            &load_limits,
            0,
            (&prefill_list, &prefill_ids, None),
            None,
            &clock,
            t0,
        );
        admitted.staffed(
            &load_limits,
            1,
            (&decode_list, &decode_ids, None),
            None,
            &clock,
            t0,
        );
        assert!(load_limits.open());

        // Close decode via NotReady, then mark decode Ready again and restate the pair while prefill panics.
        decode.set_status(WorkerStatus::NotReady);
        let t1 = t0 + Duration::from_secs(1);
        admitted.swept(&clock, t1);
        assert!(!load_limits.open());

        decode.set_status(WorkerStatus::Ready);
        if panic_bit == PANIC_STATUS {
            prefill.set_status(WorkerStatus::NotReady);
        }
        masks[0].store(panic_bit, SeqCst);

        let target = Target {
            id: prefill_ids[0],
            dp_rank: 0,
            pair: Some(Pair {
                decode_id: decode_ids[0],
                decode_dp_rank: 0,
                ..Pair::default()
            }),
            ..Target::default()
        };
        assert_eq!(
            admitted
                .restated_of(&target, &clock, t1 + Duration::from_millis(50))
                .1,
            1,
            "bit={panic_bit}: restated_of must count exactly one fault"
        );
        assert!(
            load_limits.open(),
            "bit={panic_bit}: restated_of must still restate decode and publish latch"
        );
        let prefill_member = admitted
            .member_of(&load_limits, 0, (prefill_ids[0], 0))
            .expect("prefill member");
        assert_eq!(
            prefill_member.load.over.load(SeqCst) & NOT_READY != 0,
            panic_bit == PANIC_STATUS,
            "bit={panic_bit}: PANIC_STATUS after healthy == false must preserve NOT_READY"
        );
        assert_restating_even(&admitted, &load_limits, 0, &prefill_ids);
        assert_restating_even(&admitted, &load_limits, 1, &decode_ids);
        masks[0].store(0, SeqCst);
    }
}

#[test]
fn panic_payload_drops_after_kept_unlocks_and_allows_reentrant_sweep() {
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "joiner",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [1],
    );
    let admitted = Arc::new(admitted);
    let limits0 = admitted.load_limits(0, MODEL).expect("batch");
    let limits1 = admitted.load_limits(1, MODEL).expect("joiner");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let mask = Arc::new(AtomicU8::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let hook_mask = Arc::clone(&mask);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if hook_admitted.kept.is_locked() {
            hook_locked.store(true, SeqCst);
            return;
        }
        hook_mask.store(0, SeqCst);
        let _ = hook_admitted.swept(&hook_clock, t0 + Duration::from_secs(10));
        hook_reentered.fetch_add(1, SeqCst);
    });

    let w0 = panicking_reads_with(ready_worker(&url_of(0), MODEL), Arc::clone(&mask), on_drop);
    let w1 = ready_worker(&url_of(1), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let initial = queued_snapshot(&[(0, 10), (1, 10)], t0);
    admitted.staffed(
        &limits0,
        0,
        (&workers, &*ids, None),
        Some(&initial),
        &clock,
        t0,
    );

    // 1. reported()
    mask.store(PANIC_URL, SeqCst);
    assert_eq!(
        admitted.reported(
            &queued_snapshot(&[(0, 0), (1, 0)], t0 + Duration::from_millis(50)),
            &clock,
            t0 + Duration::from_millis(50)
        ),
        1
    );
    assert!(
        !saw_locked.load(SeqCst),
        "reported must unlock kept before dropping panic payload"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "payload Drop must re-enter swept cleanly after reported"
    );

    // 2. swept()
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(faults, 1);
    drop(deferred);
    assert!(
        !saw_locked.load(SeqCst),
        "swept must unlock kept before dropping panic payload"
    );
    assert_eq!(
        reentered.load(SeqCst),
        2,
        "payload Drop must re-enter swept cleanly after swept"
    );

    // 3. staffed_into()
    let other_only: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    let mut deferred = DeferredDrops::default();
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (_, faults) = admitted.staffed_into(
        &limits1,
        0,
        (&other_only, &[ids[1]], None),
        None,
        (&clock, t0 + Duration::from_secs(2)),
        &mut deferred,
    );
    assert_eq!(faults, 1);
    drop(deferred);
    assert!(
        !saw_locked.load(SeqCst),
        "staffed_into must unlock kept before dropping panic payload"
    );
    assert_eq!(reentered.load(SeqCst), 3);

    // 4. refresh()
    admitted.hear_no_report();
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.refresh(&clock, t0 + Duration::from_secs(3)).1, 1);
    assert!(
        !saw_locked.load(SeqCst),
        "refresh must unlock kept before dropping panic payload"
    );
    assert_eq!(reentered.load(SeqCst), 4);

    // 5. restated_of()
    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted
            .restated_of(&target, &clock, t0 + Duration::from_secs(4))
            .1,
        1
    );
    assert!(
        !saw_locked.load(SeqCst),
        "restated_of must unlock kept before dropping panic payload"
    );
    assert_eq!(reentered.load(SeqCst), 5);

    // 6. Unwind mid-pass: panic payload from an earlier worker still drops unlocked.
    let mut unwound_reentries = 0;
    for panicker in [0_usize, 1] {
        let mut a = Admitted::new(1);
        a.admit(
            "batch",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let a = Arc::new(a);
        let lim = a.load_limits(0, MODEL).expect("batch");
        let u_locked = Arc::new(AtomicBool::new(false));
        let u_reentered = Arc::new(AtomicUsize::new(0));
        let u_masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let ha = Arc::clone(&a);
        let hc = Arc::clone(&clock);
        let hl = Arc::clone(&u_locked);
        let hr = Arc::clone(&u_reentered);
        let hm = Arc::clone(&u_masks[panicker]);
        let u_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if ha.kept.is_locked() {
                hl.store(true, SeqCst);
                return;
            }
            hm.store(0, SeqCst);
            let _ = ha.swept(&hc, t0 + Duration::from_secs(12));
            hr.fetch_add(1, SeqCst);
        });
        let ws: Arc<[Arc<dyn Worker>]> = (0..2)
            .map(|at| {
                let raw = ready_worker(&url_of(at), MODEL);
                if at == panicker {
                    panicking_reads_with(raw, Arc::clone(&u_masks[at]), Arc::clone(&u_drop))
                } else {
                    raw
                }
            })
            .collect();
        let w_ids: Vec<_> = ws.iter().map(|w| worker_id(&**w)).collect();
        a.staffed(&lim, 0, (&ws, &*w_ids, None), None, &clock, t0);
        u_masks[panicker].store(PANIC_ROUTING_STATE, SeqCst);
        look::on_the_look_step(|| panic_any("mid-pass unwind"));
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = a.swept(&clock, t0 + Duration::from_secs(1));
        }));
        assert!(res.is_err(), "mid-pass hook unwinds out of swept");
        assert!(
            !u_locked.load(SeqCst),
            "panicker={panicker}: payload must drop unlocked even on unwind"
        );
        unwound_reentries += u_reentered.load(SeqCst);
    }
    assert!(
        unwound_reentries >= 1,
        "at least one order captured a payload before mid-pass unwind"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_url_panic_retries_missed_report_on_unrelated_publication_and_sweep() {
    let registry = Arc::new(WorkerRegistry::new());
    let masks = [
        Arc::new(AtomicU8::new(0)),
        Arc::new(AtomicU8::new(0)),
        Arc::new(AtomicU8::new(0)),
    ];
    let workers: Vec<Arc<dyn Worker>> = (0..3)
        .map(|at| {
            let w = panicking_reads(ready_worker(&url_of(at), MODEL), Arc::clone(&masks[at]));
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for w in &workers {
        monitor.apply_pushed_load(w, 0, &QueuedSample(0), t0);
    }
    monitor.flush_pushed_for_test();
    let initial = monitor.load_snapshot();

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&limits, 0, (&list, &*ids, None), Some(&initial), &clock, t0);
    assert_eq!(admitted.reported(&initial, &clock, t0), 0);
    assert!(limits.open());

    // Case A: transient url() panic on w0 at P1; w0 heals; P2 only changes w2.
    let t1 = t0 + Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(10), t1);
    monitor.apply_pushed_load(&workers[1], 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    let p1 = monitor.load_snapshot();
    masks[0].store(PANIC_URL, SeqCst);
    assert_eq!(admitted.reported(&p1, &clock, t1), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(true)
    );

    masks[0].store(0, SeqCst);
    let t2 = t1 + Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[2], 0, &QueuedSample(10), t2);
    monitor.flush_pushed_for_test();
    let p2 = monitor.load_snapshot();
    assert_eq!(admitted.reported(&p2, &clock, t2), 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "unrelated publication P2 must retry w0 and apply its missed P1 report"
    );
    assert!(!limits.open(), "all three workers are now overloaded");

    // Case B: transient url() panic on w0 at P3; w0 heals; no P4 arrives, only a sweep.
    let t3 = t2 + Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(0), t3);
    monitor.flush_pushed_for_test();
    let p3 = monitor.load_snapshot();
    masks[0].store(PANIC_URL, SeqCst);
    assert_eq!(admitted.reported(&p3, &clock, t3), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true)
    );

    masks[0].store(0, SeqCst);
    let (_, faults) = admitted.swept(&clock, t3 + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false),
        "sweep must retry failed w0 against latest snapshot and apply P3"
    );
    assert!(limits.open());
}

#[test]
fn report_only_worker_reapplies_stored_report_after_readiness_panic_recovers() {
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0])),
        panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("report_only", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("report_only");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    // Staff with no report so both workers start Ready with `valid_through == u64::MAX`.
    admitted.staffed(&limits, 0, (&workers, &*ids, None), None, &clock, t0);

    let t1 = t0 + Duration::from_millis(50);
    let snap = queued_snapshot(&[(0, 10), (1, 0)], t1);
    masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&snap, &clock, t1), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false)
    );

    // Recover with no readiness change and no newer publication: next sweep must apply stored report.
    masks[0].store(0, SeqCst);
    let (_, faults) = admitted.swept(&clock, t1 + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "unchanged-health sweep must apply the report recorded before readiness panicked"
    );
    // Expiry was also published: refreshing past MAX_AGE uncounts the report.
    let (_, faults) = admitted.refresh(&clock, t1 + MAX_AGE + Duration::from_secs(1));
    assert_eq!(faults, 0);
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(0.0, 0)],
        "published expiry uncounts report after MAX_AGE"
    );
}

#[test]
fn persistently_panicking_expired_worker_does_not_force_per_request_refresh() {
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0])),
        panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap = queued_snapshot(&[(0, 10), (1, 10)], t0);
    admitted.staffed(&limits, 0, (&workers, &*ids, None), Some(&snap), &clock, t0);

    masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    assert_eq!(admitted.refresh(&clock, t_exp), (false, 1));
    // Subsequent request-side refreshes must stay on the fast path with zero faults.
    assert_eq!(
        admitted.refresh(&clock, t_exp + Duration::from_millis(1)),
        (false, 0),
        "persistently panicking expired worker must not keep request-side deadline due"
    );
    assert_eq!(
        admitted.refresh(&clock, t_exp + Duration::from_millis(2)),
        (false, 0)
    );
    // Upkeep sweep still retries once per sweep and expires w0 once it heals.
    assert_eq!(admitted.swept(&clock, t_exp + Duration::from_secs(1)).1, 1);
    masks[0].store(0, SeqCst);
    assert_eq!(admitted.swept(&clock, t_exp + Duration::from_secs(2)).1, 0);
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(0.0, 0)],
        "recovered worker expires its stale report on sweep"
    );
}

#[test]
fn reentrant_panicking_payload_destructor_is_bounded_by_release_depth() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let mask = Arc::new(AtomicU8::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_active = Arc::clone(&active);
    let hook_peak = Arc::clone(&peak);
    let hook_calls = Arc::clone(&calls);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let depth = hook_active.fetch_add(1, SeqCst) + 1;
        hook_peak.fetch_max(depth, SeqCst);
        hook_calls.fetch_add(1, SeqCst);
        if depth < 32 {
            let _ = hook_admitted.swept(&hook_clock, t0 + Duration::from_secs(10));
        }
        hook_active.fetch_sub(1, SeqCst);
    });

    let w0 = panicking_reads_with(ready_worker(&url_of(0), MODEL), Arc::clone(&mask), on_drop);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(faults, 1);
    drop(deferred);
    assert_eq!(
        peak.load(SeqCst),
        4,
        "reentrant payload drops must stop at shared RELEASE_DEPTH"
    );
    assert_eq!(calls.load(SeqCst), 4);
    assert_eq!(active.load(SeqCst), 0);

    // Depth counter resets cleanly for a subsequent independent pass.
    let (deferred2, faults2) = admitted.swept(&clock, t0 + Duration::from_secs(2));
    assert_eq!(faults2, 1);
    drop(deferred2);
    assert_eq!(peak.load(SeqCst), 4);
    assert_eq!(calls.load(SeqCst), 8);
    assert_eq!(active.load(SeqCst), 0);
    mask.store(0, SeqCst);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn mid_pass_unwind_preserves_pending_retries_across_sweep_and_incremental_publication() {
    // Part A: sweep unwind keeps pending retry so the next unchanged-health sweep applies it.
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0])),
        panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("report_only", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("report_only");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &*ids, None), None, &clock, t0);

    let t1 = t0 + Duration::from_millis(50);
    let snap = queued_snapshot(&[(0, 10), (1, 0)], t1);
    masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&snap, &clock, t1), 1);

    masks[0].store(0, SeqCst);
    look::on_the_look_step(|| panic_any("mid-pass sweep unwind"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = admitted.swept(&clock, t1 + Duration::from_secs(1));
    }));
    assert!(unwound.is_err());

    let (_, faults) = admitted.swept(&clock, t1 + Duration::from_secs(2));
    assert_eq!(faults, 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "sweep unwind must not drop pending retries for report-only workers"
    );
    assert_eq!(
        admitted.refresh(&clock, t1 + MAX_AGE + Duration::from_secs(1)),
        (false, 0)
    );
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(uses, [(0.0, 0)]);

    // Part B: incremental publication unwind keeps pending retries when another URL unwinds.
    let registry = Arc::new(WorkerRegistry::new());
    let inc_masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let inc_workers: Vec<Arc<dyn Worker>> = (0..2)
        .map(|at| {
            let w = panicking_reads(ready_worker(&url_of(at), MODEL), Arc::clone(&inc_masks[at]));
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let mut inc_admitted = Admitted::new(1);
    let inc_rule = expiring_queued_rule(&mut inc_admitted, 5.0);
    inc_admitted.admit("ro_inc", (i32::MIN, -1), vec![inc_rule], COUNT_ONLY, [0]);
    let inc_limits = inc_admitted.load_limits(0, MODEL).expect("ro_inc");
    let inc_list: Arc<[Arc<dyn Worker>]> = inc_workers.clone().into();
    let inc_ids: Vec<_> = inc_list.iter().map(|w| worker_id(&**w)).collect();
    inc_admitted.staffed(
        &inc_limits,
        0,
        (&inc_list, &*inc_ids, None),
        None,
        &clock,
        t0,
    );

    monitor.apply_pushed_load(&inc_workers[0], 0, &QueuedSample(10), t1);
    monitor.apply_pushed_load(&inc_workers[1], 0, &QueuedSample(0), t1);
    monitor.flush_pushed_for_test();
    let p1 = monitor.load_snapshot();
    inc_masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(inc_admitted.reported(&p1, &clock, t1), 1);

    inc_masks[0].store(0, SeqCst);
    let t2 = t1 + Duration::from_millis(50);
    monitor.apply_pushed_load(&inc_workers[1], 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    let p2 = monitor.load_snapshot();
    look::on_the_look_step(|| panic_any("mid-pass incremental unwind"));
    let unwound_inc = catch_unwind(AssertUnwindSafe(|| {
        let _ = inc_admitted.reported(&p2, &clock, t2);
    }));
    assert!(unwound_inc.is_err());

    let (_, faults) = inc_admitted.swept(&clock, t2 + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert_eq!(
        inc_admitted
            .verdicts(&inc_limits, Some(-100))
            .overloaded(Role::Single, (inc_ids[0], 0)),
        Some(true),
        "incremental publication unwind must not drop pending retries"
    );
}

#[test]
fn persistent_url_panic_still_restates_readiness_and_cached_load_on_sweep_while_keeping_retry() {
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0])),
        panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let initial = queued_snapshot(&[(0, 0), (1, 10)], t0);

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    admitted.staffed(
        &limits,
        0,
        (&workers, &*ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    assert_eq!(admitted.reported(&initial, &clock, t0), 0);
    assert!(limits.open(), "w0 starts open");

    let mut report_only = Admitted::new(1);
    let ro_rule = expiring_queued_rule(&mut report_only, 5.0);
    report_only.admit("ro", (i32::MIN, -1), vec![ro_rule], COUNT_ONLY, [0]);
    let ro_limits = report_only.load_limits(0, MODEL).expect("ro");
    report_only.staffed(
        &ro_limits,
        0,
        (&workers, &*ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    assert_eq!(report_only.reported(&initial, &clock, t0), 0);
    let ro_uses = || {
        let mut uses = Vec::new();
        report_only.uses(|u| uses.push((u.used, u.workers)));
        uses
    };
    assert_eq!(ro_uses(), [(10.0, 2)]);

    let t1 = t0 + Duration::from_secs(1);
    let p1 = queued_snapshot(&[(0, 10), (1, 10)], t1);
    masks[0].store(PANIC_URL, SeqCst);
    assert_eq!(admitted.reported(&p1, &clock, t1), 1);
    assert_eq!(report_only.reported(&p1, &clock, t1), 1);
    assert!(limits.open());
    assert_eq!(ro_uses(), [(10.0, 2)]);

    // Persistent url() panic: NotReady must still take effect on sweep and drop queue capacity.
    workers[0].set_status(WorkerStatus::NotReady);
    let t2 = t0 + Duration::from_secs(2);
    assert_eq!(admitted.swept(&clock, t2).1, 1);
    assert_eq!(report_only.swept(&clock, t2).1, 1);
    let w0_member = admitted
        .member_of(&limits, 0, (ids[0], 0))
        .expect("w0 member");
    let ro_w0 = report_only
        .member_of(&ro_limits, 0, (ids[0], 0))
        .expect("ro w0 member");
    assert_ne!(
        w0_member.load.over.load(SeqCst) & NOT_READY,
        0,
        "persistent url() panic must not block NOT_READY update on sweep"
    );
    assert!(
        !limits.open(),
        "NotReady worker must stop contributing capacity despite url() panic"
    );
    assert_ne!(
        ro_w0.load.over.load(SeqCst) & NOT_READY,
        0,
        "report-only sweep must still mark NotReady despite url() panic"
    );
    assert_eq!(
        ro_uses(),
        [(10.0, 1)],
        "NotReady worker must drop from report-only counted workers despite url() panic"
    );

    // Return Ready while url() still panics: cached t0 report reopens until t0 + MAX_AGE expires.
    workers[0].set_status(WorkerStatus::Ready);
    let t3 = t0 + Duration::from_secs(3);
    assert_eq!(admitted.swept(&clock, t3).1, 1);
    assert_eq!(report_only.swept(&clock, t3).1, 1);
    assert_eq!(w0_member.load.over.load(SeqCst) & NOT_READY, 0);
    assert_eq!(ro_w0.load.over.load(SeqCst) & NOT_READY, 0);
    assert!(limits.open());
    assert_eq!(ro_uses(), [(10.0, 2)]);

    // Past cached t0 expiry (still before p1's t1 + MAX_AGE) while url() still panics: cached load expires.
    let t4 = t0 + MAX_AGE + Duration::from_millis(100);
    assert_eq!(admitted.swept(&clock, t4).1, 1);
    assert_eq!(report_only.swept(&clock, t4).1, 1);
    let mut cached_exp = Vec::new();
    admitted.uses(|u| cached_exp.push((u.used, u.workers)));
    assert_eq!(
        cached_exp,
        [(10.0, 1)],
        "cached load must expire on sweep even while url() still panics"
    );
    assert!(!limits.open());
    assert_eq!(ro_uses(), [(10.0, 1)]);

    // Heal url() with no new publication: pending snapshot retry still applies p1 from latest_heard.
    masks[0].store(0, SeqCst);
    let t5 = t0 + MAX_AGE + Duration::from_millis(200);
    assert_eq!(admitted.swept(&clock, t5).1, 0);
    assert_eq!(report_only.swept(&clock, t5).1, 0);
    let mut recovered = Vec::new();
    admitted.uses(|u| recovered.push((u.used, u.workers)));
    assert_eq!(
        recovered,
        [(20.0, 2)],
        "snapshot retry must stay pending across sweeps and apply p1 on recovery"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true)
    );
    let mut ro_recovered = Vec::new();
    report_only.uses(|u| ro_recovered.push((u.used, u.workers)));
    assert_eq!(ro_recovered, [(20.0, 2)]);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_panic_before_expiry_preserves_unexpired_deadline_for_first_post_expiry_refresh()
{
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    // Case A: sweep / full-walk failure branch preserves w0's future deadline (earlier than w1's).
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0])),
        panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let snap0 = queued_snapshot(&[(0, 10)], t0);
    admitted.staffed(
        &limits,
        0,
        (&workers, &*ids, None),
        Some(&snap0),
        &clock,
        t0,
    );
    let t_w1 = t0 + Duration::from_secs(5);
    assert_eq!(
        admitted.reported(&queued_snapshot(&[(1, 10)], t_w1), &clock, t_w1),
        0
    );

    let t_before = t0 + MAX_AGE - Duration::from_secs(1);
    masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.swept(&clock, t_before).1, 1);
    masks[0].store(0, SeqCst);

    // First request past w0's expiry (still before w1's t_w1 + MAX_AGE) must expire w0.
    let t_after = t0 + MAX_AGE + Duration::from_secs(1);
    assert_eq!(admitted.refresh(&clock, t_after), (false, 0));
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(10.0, 1)],
        "sweep panic before expiry must preserve w0's unexpired deadline"
    );

    // Case B: incremental publication failure branch preserves w0's future deadline.
    let registry = Arc::new(WorkerRegistry::new());
    let inc_masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let inc_workers: Vec<Arc<dyn Worker>> = (0..2)
        .map(|at| {
            let w = panicking_reads(ready_worker(&url_of(at), MODEL), Arc::clone(&inc_masks[at]));
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let mut inc_admitted = Admitted::new(1);
    let inc_rule = expiring_queued_and_sent(&mut inc_admitted, 5.0);
    inc_admitted.admit("batch_inc", (i32::MIN, -1), vec![inc_rule], COUNT_ONLY, [0]);
    let inc_limits = inc_admitted.load_limits(0, MODEL).expect("batch_inc");
    let inc_list: Arc<[Arc<dyn Worker>]> = inc_workers.clone().into();
    let inc_ids: Vec<_> = inc_list.iter().map(|w| worker_id(&**w)).collect();

    monitor.apply_pushed_load(&inc_workers[0], 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let p0 = monitor.load_snapshot();
    inc_admitted.staffed(
        &inc_limits,
        0,
        (&inc_list, &*inc_ids, None),
        Some(&p0),
        &clock,
        t0,
    );
    assert_eq!(inc_admitted.reported(&p0, &clock, t0), 0);

    monitor.apply_pushed_load(&inc_workers[1], 0, &QueuedSample(10), t_w1);
    monitor.flush_pushed_for_test();
    assert_eq!(
        inc_admitted.reported(&monitor.load_snapshot(), &clock, t_w1),
        0
    );

    // Incremental publication for w0 before expiry panics in routing_state().
    monitor.apply_pushed_load(&inc_workers[0], 0, &QueuedSample(8), t_before);
    monitor.flush_pushed_for_test();
    let p_before = monitor.load_snapshot();
    inc_masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(inc_admitted.reported(&p_before, &clock, t_before), 1);
    inc_masks[0].store(0, SeqCst);

    // First request past w0's original t0 + MAX_AGE deadline must refresh and apply w0's stored t_before report.
    assert_eq!(inc_admitted.refresh(&clock, t_after), (false, 0));
    let mut inc_uses = Vec::new();
    inc_admitted.uses(|u| inc_uses.push((u.used, u.workers)));
    assert_eq!(
        inc_uses,
        [(18.0, 2)],
        "incremental panic before expiry must preserve w0's unexpired deadline"
    );
    // Once t_before + MAX_AGE also passes, both w0 and w1 expire.
    assert_eq!(
        inc_admitted.refresh(&clock, t_before + MAX_AGE + Duration::from_secs(1)),
        (false, 0)
    );
    let mut inc_after = Vec::new();
    inc_admitted.uses(|u| inc_after.push((u.used, u.workers)));
    assert_eq!(inc_after, [(0.0, 0)]);
}

#[test]
fn persistent_metadata_panic_still_marks_not_ready_and_keeps_window_retry() {
    let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        panicking_worker(0, Some(4), Arc::clone(&masks[0])),
        panicking_worker(1, Some(4), Arc::clone(&masks[1])),
    ]);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let mut admitted = Admitted::new(3);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let window_rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(
            &[(RUNNING, 1.0), (CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )
    };
    let ro_window_rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(RUNNING, 1.0)], 1.0, None)
    };
    admitted.admit(
        "windowed",
        (i32::MIN, -1),
        vec![window_rule],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [1],
    );
    admitted.admit(
        "ro_windowed",
        (i32::MIN, -1),
        vec![ro_window_rule],
        COUNT_ONLY,
        [2],
    );
    let limits_w = admitted.load_limits(0, MODEL).expect("windowed");
    let limits_p = admitted.load_limits(1, MODEL).expect("plain");
    let limits_ro = admitted.load_limits(2, MODEL).expect("ro_windowed");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    // w0 has cached max_running == 0 (forces metadata() lookup) and is open; w1 is NotReady.
    workers[1].set_status(WorkerStatus::NotReady);
    let initial = running_snapshot(&[(0, 1, 0), (1, 4, 0)], t0);
    for limits in [&limits_w, &limits_p, &limits_ro] {
        admitted.staffed(
            limits,
            0,
            (&workers, &*ids, None),
            Some(&initial),
            &clock,
            t0,
        );
    }
    assert!(limits_w.open());
    assert!(limits_p.open());

    masks[0].store(PANIC_METADATA, SeqCst);
    workers[0].set_status(WorkerStatus::NotReady);
    let t1 = t0 + Duration::from_secs(1);
    assert_eq!(admitted.swept(&clock, t1).1, 1);
    for limits in [&limits_w, &limits_p, &limits_ro] {
        let m = admitted
            .member_of(limits, 0, (ids[0], 0))
            .expect("w0 member");
        assert_ne!(
            m.load.over.load(SeqCst) & NOT_READY,
            0,
            "metadata() panic must still apply NOT_READY on {}",
            limits.name()
        );
    }
    assert!(
        !limits_w.open(),
        "NotReady worker must stop contributing windowed queue capacity despite metadata() panic"
    );
    assert!(
        !limits_p.open(),
        "NotReady worker must stop contributing plain queue capacity despite metadata() panic"
    );
    let mut ro_uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "ro_windowed" {
            ro_uses.push((u.used, u.workers));
        }
    });
    assert_eq!(ro_uses, [(0.0, 0)]);

    // Window lookup stays pending while metadata() still panics, and Ready does not falsely reopen.
    workers[0].set_status(WorkerStatus::Ready);
    let t2 = t0 + Duration::from_secs(2);
    assert_eq!(admitted.swept(&clock, t2).1, 1);
    assert!(!limits_w.open());

    // Healing metadata() with no new publication completes the pending window lookup and reopens.
    masks[0].store(0, SeqCst);
    let t3 = t0 + Duration::from_secs(3);
    assert_eq!(admitted.swept(&clock, t3).1, 0);
    assert!(limits_w.open());
    assert!(limits_p.open());
    let mut healed_ro = Vec::new();
    admitted.uses(|u| {
        if u.admission == "ro_windowed" {
            healed_ro.push((u.used, u.workers));
        }
    });
    assert_eq!(healed_ro, [(1.0, 1)]);
}

#[test]
fn reentrant_panicking_payload_destructors_across_many_workers_bound_nested_releases() {
    const N: usize = 10;
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let nested_calls = Arc::new(AtomicUsize::new(0));
    let masks: Vec<_> = (0..N).map(|_| Arc::new(AtomicU8::new(0))).collect();
    let workers_vec: Vec<Arc<dyn Worker>> = (0..N)
        .map(|at| {
            let hook_admitted = Arc::clone(&admitted);
            let hook_clock = Arc::clone(&clock);
            let hook_active = Arc::clone(&active);
            let hook_peak = Arc::clone(&peak);
            let hook_calls = Arc::clone(&calls);
            let hook_nested = Arc::clone(&nested_calls);
            let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                let depth = hook_active.fetch_add(1, SeqCst) + 1;
                hook_peak.fetch_max(depth, SeqCst);
                let seen = hook_calls.fetch_add(1, SeqCst) + 1;
                if depth > 1 {
                    hook_nested.fetch_add(1, SeqCst);
                }
                if depth < 32 && seen < 500 {
                    let _ = hook_admitted.swept(&hook_clock, t0 + Duration::from_secs(10));
                }
                hook_active.fetch_sub(1, SeqCst);
            });
            panicking_reads_with(
                ready_worker(&url_of(at), MODEL),
                Arc::clone(&masks[at]),
                on_drop,
            )
        })
        .collect();
    let workers: Arc<[Arc<dyn Worker>]> = workers_vec.into();
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&limits, 0, (&workers, &*ids, None), None, &clock, t0);

    for mask in &masks {
        mask.store(PANIC_ROUTING_STATE, SeqCst);
    }
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(faults, N as u64);
    drop(deferred);
    assert_eq!(peak.load(SeqCst), 4);
    assert_eq!(
        nested_calls.load(SeqCst),
        3,
        "aggregate nested drops across all {N} siblings must stop at RELEASE_DEPTH - 1"
    );
    assert_eq!(
        calls.load(SeqCst),
        N + 3,
        "total drops must stay linear (N top-level + RELEASE_DEPTH - 1 nested)"
    );
    assert_eq!(active.load(SeqCst), 0);

    // Budget resets cleanly for the next independent sweep.
    let (deferred2, faults2) = admitted.swept(&clock, t0 + Duration::from_secs(2));
    assert_eq!(faults2, N as u64);
    drop(deferred2);
    assert_eq!(peak.load(SeqCst), 4);
    assert_eq!(nested_calls.load(SeqCst), 6);
    assert_eq!(calls.load(SeqCst), 2 * (N + 3));
    assert_eq!(active.load(SeqCst), 0);
    for mask in &masks {
        mask.store(0, SeqCst);
    }

    // Normal non-reentrant payloads across all N workers still drop with zero leaks.
    let mut normal = Admitted::new(1);
    normal.admit(
        "normal",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let normal_limits = normal.load_limits(0, MODEL).expect("normal");
    let normal_drops = Arc::new(AtomicUsize::new(0));
    let normal_masks: Vec<_> = (0..N).map(|_| Arc::new(AtomicU8::new(0))).collect();
    let normal_workers: Arc<[Arc<dyn Worker>]> = (0..N)
        .map(|at| {
            let counter = Arc::clone(&normal_drops);
            let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                counter.fetch_add(1, SeqCst);
            });
            panicking_reads_with(
                ready_worker(&url_of(at), MODEL),
                Arc::clone(&normal_masks[at]),
                on_drop,
            )
        })
        .collect::<Vec<_>>()
        .into();
    let normal_ids: Vec<_> = normal_workers.iter().map(|w| worker_id(&**w)).collect();
    normal.staffed(
        &normal_limits,
        0,
        (&normal_workers, &*normal_ids, None),
        None,
        &clock,
        t0,
    );
    for mask in &normal_masks {
        mask.store(PANIC_ROUTING_STATE, SeqCst);
    }
    let (d, f) = normal.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(f, N as u64);
    drop(d);
    assert_eq!(normal_drops.load(SeqCst), N);
}

#[test]
fn restate_live_load_panic_payload_drops_after_kept_unlocks_and_allows_reentrant_sweep() {
    struct RecoverOnDrop {
        admitted: Arc<Admitted>,
        clock: Arc<DecisionClock>,
        at: Instant,
        armed: Arc<AtomicBool>,
        url_mask: Arc<AtomicU8>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicUsize>,
    }
    impl Drop for RecoverOnDrop {
        fn drop(&mut self) {
            if self.admitted.kept.is_locked() {
                self.saw_locked.store(true, SeqCst);
                return;
            }
            self.armed.store(false, SeqCst);
            self.url_mask.store(0, SeqCst);
            let _ = self.admitted.swept(&self.clock, self.at);
            self.reentered.fetch_add(1, SeqCst);
        }
    }

    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    admitted.admit("live", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("live");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let url_mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&url_mask));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    // Trigger a URL panic first so the sweep runs the cached-load fallback forced restate.
    let t1 = t0 + Duration::from_secs(1);
    url_mask.store(PANIC_URL, SeqCst);
    assert_eq!(
        admitted.reported(&queued_snapshot(&[(0, 0)], t1), &clock, t1),
        1
    );

    let armed = Arc::new(AtomicBool::new(true));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_mask = Arc::clone(&url_mask);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let _hook = on_worker_load(move |_| {
        if hook_armed.load(SeqCst) {
            panic_any(RecoverOnDrop {
                admitted: Arc::clone(&hook_admitted),
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(3),
                armed: Arc::clone(&hook_armed),
                url_mask: Arc::clone(&hook_mask),
                saw_locked: Arc::clone(&hook_locked),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });

    let t2 = t0 + Duration::from_secs(2);
    let (deferred, faults) = admitted.swept(&clock, t2);
    assert_eq!(faults, 1, "only the url() panic counts as an upkeep fault");
    assert!(
        !saw_locked.load(SeqCst),
        "live-load panic payload must not drop while kept is locked"
    );
    drop(deferred);
    assert!(
        !saw_locked.load(SeqCst),
        "deferred live-load payload must drop after kept unlocks"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "RecoverOnDrop must re-enter swept cleanly without deadlocking"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false),
        "reentrant sweep inside RecoverOnDrop must clear load_panicked"
    );
}

#[tokio::test]
async fn withdrawal_panic_before_expiry_invalidates_immediately_and_parks_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(10, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );
    assert!(p0.report_for(&worker).is_some());

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(true)
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    // Withdrawal arrives before expiry while routing_state() transiently panics.
    let t_before = t0 + MAX_AGE - Duration::from_secs(1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&withdrawn, &clock, t_before), 1);

    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(0.0, 0)],
        "panicking withdrawal before expiry must invalidate report-dependent rule immediately"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );

    mask.store(0, SeqCst);
    let t_after = t0 + MAX_AGE + Duration::from_secs(1);
    assert_eq!(admitted.refresh(&clock, t_after), (false, 0));
    uses.clear();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(uses, [(0.0, 0)]);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );
    monitor.stop().await;
    server.abort_all();
}

#[test]
fn reentrant_double_sweep_payload_destructor_stays_bounded_by_release_depth() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let mask = Arc::new(AtomicU8::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_active = Arc::clone(&active);
    let hook_peak = Arc::clone(&peak);
    let hook_calls = Arc::clone(&calls);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let depth = hook_active.fetch_add(1, SeqCst) + 1;
        hook_peak.fetch_max(depth, SeqCst);
        let seen = hook_calls.fetch_add(1, SeqCst) + 1;
        if depth < 32 && seen < 500 {
            let _ = hook_admitted.swept(&hook_clock, t0 + Duration::from_secs(10));
            let _ = hook_admitted.swept(&hook_clock, t0 + Duration::from_secs(11));
        }
        hook_active.fetch_sub(1, SeqCst);
    });

    let w0 = panicking_reads_with(ready_worker(&url_of(0), MODEL), Arc::clone(&mask), on_drop);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(faults, 1);
    drop(deferred);
    assert_eq!(
        peak.load(SeqCst),
        4,
        "double-reentrant payload drops must stay within RELEASE_DEPTH"
    );
    assert_eq!(
        calls.load(SeqCst),
        4,
        "double-reentrant payload drops must not reset depth or budget between reentries"
    );
    assert_eq!(active.load(SeqCst), 0);

    let (deferred2, faults2) = admitted.swept(&clock, t0 + Duration::from_secs(2));
    assert_eq!(faults2, 1);
    drop(deferred2);
    assert_eq!(peak.load(SeqCst), 4);
    assert_eq!(calls.load(SeqCst), 8);
    assert_eq!(active.load(SeqCst), 0);
    mask.store(0, SeqCst);
}

struct ReenterOnDrop {
    admitted: Arc<Admitted>,
    clock: Arc<DecisionClock>,
    at: Instant,
    armed: Arc<AtomicBool>,
    saw_locked: Arc<AtomicBool>,
    reentered: Arc<AtomicUsize>,
}

impl Drop for ReenterOnDrop {
    fn drop(&mut self) {
        if self.admitted.kept.is_locked() {
            self.saw_locked.store(true, SeqCst);
            return;
        }
        self.armed.store(false, SeqCst);
        let _ = self.admitted.swept(&self.clock, self.at);
        self.reentered.fetch_add(1, SeqCst);
    }
}

#[test]
fn usage_scrape_live_load_panic_payload_drops_after_kept_unlocks() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    admitted.admit("live", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("live");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let w0 = ready_worker(&url_of(0), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    let armed = Arc::new(AtomicBool::new(true));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let _hook = on_worker_load(move |_| {
        if hook_armed.load(SeqCst) {
            panic_any(ReenterOnDrop {
                admitted: Arc::clone(&hook_admitted),
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(2),
                armed: Arc::clone(&hook_armed),
                saw_locked: Arc::clone(&hook_locked),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });

    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.ceiling)));
    assert_eq!(uses, [(10.0, 10.0)]);
    assert!(
        !saw_locked.load(SeqCst),
        "usage scrape panic payload must not drop while kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "usage scrape panic payload destructor must re-enter swept cleanly"
    );
}

#[test]
fn recheck_unobservable_live_load_panic_payload_drops_after_kept_unlocks() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    admitted.admit("live", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("live");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let w0 = without_runtime_state(ready_worker(&url_of(0), MODEL));
    let w1 = ready_worker(&url_of(1), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let ids = [worker_id(&*w0), worker_id(&*w1)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    // Part A: unobservable member recheck inside `recheck_unobservable_in_flight`.
    let armed = Arc::new(AtomicBool::new(true));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let u0 = url_of(0);
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let hook_a = on_worker_load(move |worker| {
        if worker.url() == u0 && hook_armed.load(SeqCst) {
            panic_any(ReenterOnDrop {
                admitted: Arc::clone(&hook_admitted),
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(2),
                armed: Arc::clone(&hook_armed),
                saw_locked: Arc::clone(&hook_locked),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });
    let _ = admitted.recheck_unobservable_in_flight(&limits);
    drop(hook_a);
    assert!(
        !saw_locked.load(SeqCst),
        "unobservable recheck panic payload must not drop while kept is locked"
    );
    assert_eq!(reentered.load(SeqCst), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );

    // Part B: stale observable member rejudge inside `recheck_unobservable_in_flight`.
    limits.mark_unobservable_stale();
    armed.store(true, SeqCst);
    saw_locked.store(false, SeqCst);
    reentered.store(0, SeqCst);
    let u1 = url_of(1);
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let _hook_b = on_worker_load(move |worker| {
        if worker.url() == u1 && hook_armed.load(SeqCst) {
            panic_any(ReenterOnDrop {
                admitted: Arc::clone(&hook_admitted),
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(3),
                armed: Arc::clone(&hook_armed),
                saw_locked: Arc::clone(&hook_locked),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });
    let _ = admitted.recheck_unobservable_in_flight(&limits);
    assert!(
        !saw_locked.load(SeqCst),
        "stale observable rejudge panic payload must not drop while kept is locked"
    );
    assert_eq!(reentered.load(SeqCst), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false)
    );
}

#[test]
fn post_turn_rejudge_live_load_panic_payload_drops_after_kept_unlocks() {
    // Part A: sized-ticket `fits` requests a post-turn recheck (`leave_to_restate`) during
    // `Held::restate`, and the post-turn `since.rejudged()` load read panics under `kept`.
    let mut admitted = Admitted::new(1);
    let rule = load_limit(
        &[(CostTerm::InFlight, 1.0), (CostTerm::SentTokens, 1.0)],
        100.0,
        None,
    );
    admitted.admit("sized", (i32::MIN, -1), vec![rule], sizing(COUNT_ONLY), [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("sized");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let w0 = ready_worker(&url_of(0), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    let fit_result = Arc::new(AtomicBool::new(true));
    let look_limits = Arc::clone(&limits);
    let look_fit = Arc::clone(&fit_result);
    look::on_the_look_step(move || {
        look_fit.store(
            look_limits.fits(
                Part {
                    tokens: 1,
                    uncached: 0,
                    output: 0,
                },
                FIRST,
            ),
            SeqCst,
        );
    });

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_calls = Arc::clone(&calls);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let hook_a = on_worker_load(move |_| {
        if hook_armed.load(SeqCst) && hook_calls.fetch_add(1, SeqCst) == 2 {
            panic_any(ReenterOnDrop {
                admitted: Arc::clone(&hook_admitted),
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(3),
                armed: Arc::clone(&hook_armed),
                saw_locked: Arc::clone(&hook_locked),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });

    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert!(
        !fit_result.load(SeqCst),
        "fits during restate turn must defer via leave_to_restate"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "post-turn rejudge panic payload must not drop while kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        0,
        "deferred post-turn rejudge payload must wait until DeferredDrops drops"
    );
    drop(deferred);
    drop(hook_a);
    assert!(!saw_locked.load(SeqCst));
    assert_eq!(reentered.load(SeqCst), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );

    // Part B: `Since::restated` clears an overload mark and re-checks via `judged()` under `kept`.
    let mut admitted_b = Admitted::new(1);
    let rule_b = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    admitted_b.admit("clear", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [0]);
    let admitted_b = Arc::new(admitted_b);
    let limits_b = admitted_b.load_limits(0, MODEL).expect("clear");
    let w_b = without_runtime_state(ready_worker(&url_of(1), MODEL));
    let workers_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_b)]);
    let ids_b = [worker_id(&*w_b)];
    admitted_b.staffed(&limits_b, 0, (&workers_b, &ids_b, None), None, &clock, t0);

    let guard = Placed::from(Arc::clone(&w_b)).guard(None);
    let _ = admitted_b.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(
        admitted_b
            .verdicts(&limits_b, Some(-100))
            .overloaded(Role::Single, (ids_b[0], 0)),
        Some(true)
    );
    drop(guard);

    let armed_b = Arc::new(AtomicBool::new(true));
    let calls_b = Arc::new(AtomicUsize::new(0));
    let saw_locked_b = Arc::new(AtomicBool::new(false));
    let reentered_b = Arc::new(AtomicUsize::new(0));
    let hook_admitted_b = Arc::clone(&admitted_b);
    let hook_clock_b = Arc::clone(&clock);
    let hook_armed_b = Arc::clone(&armed_b);
    let hook_calls_b = Arc::clone(&calls_b);
    let hook_locked_b = Arc::clone(&saw_locked_b);
    let hook_reentered_b = Arc::clone(&reentered_b);
    let _hook_b = on_worker_load(move |_| {
        if hook_armed_b.load(SeqCst) && hook_calls_b.fetch_add(1, SeqCst) == 1 {
            panic_any(ReenterOnDrop {
                admitted: Arc::clone(&hook_admitted_b),
                clock: Arc::clone(&hook_clock_b),
                at: t0 + Duration::from_secs(4),
                armed: Arc::clone(&hook_armed_b),
                saw_locked: Arc::clone(&hook_locked_b),
                reentered: Arc::clone(&hook_reentered_b),
            });
        }
    });

    let (deferred_b, faults_b) = admitted_b.swept(&clock, t0 + Duration::from_secs(2));
    assert_eq!(faults_b, 0);
    assert!(
        !saw_locked_b.load(SeqCst),
        "Since::restated judged() panic payload must not drop while kept is locked"
    );
    assert_eq!(reentered_b.load(SeqCst), 0);
    drop(deferred_b);
    assert!(!saw_locked_b.load(SeqCst));
    assert_eq!(reentered_b.load(SeqCst), 1);
    assert_eq!(
        admitted_b
            .verdicts(&limits_b, Some(-100))
            .overloaded(Role::Single, (ids_b[0], 0)),
        Some(false)
    );
}

#[test]
fn staffed_into_unwind_transfers_live_load_payload_to_caller_deferred_drops() {
    struct JoinReenterOnDrop {
        admitted: Arc<Admitted>,
        limits: Arc<LoadLimits>,
        workers: Arc<[Arc<dyn Worker>]>,
        ids: [WorkerId; 1],
        clock: Arc<DecisionClock>,
        at: Instant,
        cell: Arc<OnceLock<bool>>,
        in_init: Arc<AtomicBool>,
        armed: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
        saw_in_init: Arc<AtomicBool>,
        reentered: Arc<AtomicUsize>,
    }

    impl Drop for JoinReenterOnDrop {
        fn drop(&mut self) {
            if self.admitted.kept.is_locked() {
                self.saw_locked.store(true, SeqCst);
                return;
            }
            if self.in_init.load(SeqCst) {
                self.saw_in_init.store(true, SeqCst);
                return;
            }
            self.armed.store(false, SeqCst);
            let mut drops = DeferredDrops::default();
            let _ = self.cell.get_or_init(|| {
                self.admitted
                    .staffed_into(
                        &self.limits,
                        0,
                        (&self.workers, &self.ids, None),
                        None,
                        (&self.clock, self.at),
                        &mut drops,
                    )
                    .0
            });
            drop(drops);
            self.reentered.fetch_add(1, SeqCst);
        }
    }

    struct PanicOnNoWindow {
        armed: Arc<AtomicBool>,
        buf: String,
    }

    impl io::Write for PanicOnNoWindow {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed.load(SeqCst) {
                self.buf.push_str(&String::from_utf8_lossy(bytes));
                if self.buf.contains("states no running window") {
                    self.armed.store(false, SeqCst);
                    panic_any("tracing subscriber unwind on warn_of_no_window");
                }
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct InitGuard(Arc<AtomicBool>);
    impl Drop for InitGuard {
        fn drop(&mut self) {
            self.0.store(false, SeqCst);
        }
    }

    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    admitted.admit("windowed", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("windowed");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let w0 = ready_worker(&url_of(0), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];

    let cell: Arc<OnceLock<bool>> = Arc::new(OnceLock::new());
    let in_init = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let saw_in_init = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));

    let hook_admitted = Arc::clone(&admitted);
    let hook_limits = Arc::clone(&limits);
    let hook_workers = Arc::clone(&workers);
    let hook_clock = Arc::clone(&clock);
    let hook_cell = Arc::clone(&cell);
    let hook_in_init = Arc::clone(&in_init);
    let hook_armed = Arc::clone(&armed);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_saw_in_init = Arc::clone(&saw_in_init);
    let hook_reentered = Arc::clone(&reentered);
    let _hook = on_worker_load(move |_| {
        if hook_armed.load(SeqCst) {
            panic_any(JoinReenterOnDrop {
                admitted: Arc::clone(&hook_admitted),
                limits: Arc::clone(&hook_limits),
                workers: Arc::clone(&hook_workers),
                ids,
                clock: Arc::clone(&hook_clock),
                at: t0 + Duration::from_secs(1),
                cell: Arc::clone(&hook_cell),
                in_init: Arc::clone(&hook_in_init),
                armed: Arc::clone(&hook_armed),
                saw_locked: Arc::clone(&hook_locked),
                saw_in_init: Arc::clone(&hook_saw_in_init),
                reentered: Arc::clone(&hook_reentered),
            });
        }
    });

    let panic_warn = Arc::new(AtomicBool::new(true));
    let writer_flag = Arc::clone(&panic_warn);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || PanicOnNoWindow {
            armed: Arc::clone(&writer_flag),
            buf: String::new(),
        })
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        tracing::subscriber::with_default(subscriber, || {
            let mut drops = DeferredDrops::default();
            let _ = cell.get_or_init(|| {
                in_init.store(true, SeqCst);
                let _init = InitGuard(Arc::clone(&in_init));
                admitted
                    .staffed_into(
                        &limits,
                        0,
                        (&workers, &ids, None),
                        None,
                        (&clock, t0),
                        &mut drops,
                    )
                    .0
            });
            drop(drops);
        });
    }));

    assert!(
        unwound.is_err(),
        "warn_of_no_window subscriber panic must unwind staffed_into"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "live-load panic payload must not drop while kept is locked"
    );
    assert!(
        !saw_in_init.load(SeqCst),
        "staffed_into unwind must transfer live-load panic payload to caller DeferredDrops before OnceLock::get_or_init exits"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "deferred payload destructor must re-enter OnceLock::get_or_init and staffed_into cleanly"
    );
    assert!(cell.get().is_some());
}

#[test]
fn thread_teardown_sweep_after_load_pays_destroyed_never_drops_payload_under_kept() {
    struct TeardownSweep(Option<Box<dyn FnOnce()>>);
    impl Drop for TeardownSweep {
        fn drop(&mut self) {
            if let Some(run) = self.0.take() {
                run();
            }
        }
    }

    thread_local! {
        static TEARDOWN_SWEEP: RefCell<Option<TeardownSweep>> = const { RefCell::new(None) };
    }

    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    admitted.admit("live", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("live");
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();

    let w0 = ready_worker(&url_of(0), MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    admitted.staffed(&limits, 0, (&workers, &ids, None), None, &clock, t0);

    let teardown_ran = Arc::new(AtomicBool::new(false));
    let load_pays_destroyed = Arc::new(AtomicBool::new(false));
    let load_panicked = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));

    let t_admitted = Arc::clone(&admitted);
    let t_clock = Arc::clone(&clock);
    let t_ran = Arc::clone(&teardown_ran);
    let t_destroyed = Arc::clone(&load_pays_destroyed);
    let t_panicked = Arc::clone(&load_panicked);
    let t_locked = Arc::clone(&saw_locked);
    let t_reentered = Arc::clone(&reentered);

    std::thread::spawn(move || {
        let phase = Arc::new(AtomicU8::new(1));
        let armed = Arc::new(AtomicBool::new(true));
        let hook_phase = Arc::clone(&phase);
        let hook_admitted = Arc::clone(&t_admitted);
        let hook_clock = Arc::clone(&t_clock);
        let hook_armed = Arc::clone(&armed);
        let hook_panicked = Arc::clone(&t_panicked);
        let hook_locked = Arc::clone(&t_locked);
        let hook_reentered = Arc::clone(&t_reentered);
        // Register WORKER_LOAD_STEP and every admission test-hook TLS before TEARDOWN_SWEEP
        // via a healthy sweep (which does not touch LOAD_PAYS).
        let hook = on_worker_load(move |_| match hook_phase.load(SeqCst) {
            0 => panic_any("initialize LOAD_PAYS TLS"),
            2 if hook_armed.load(SeqCst) => {
                hook_panicked.store(true, SeqCst);
                panic_any(ReenterOnDrop {
                    admitted: Arc::clone(&hook_admitted),
                    clock: Arc::clone(&hook_clock),
                    at: t0 + Duration::from_secs(4),
                    armed: Arc::clone(&hook_armed),
                    saw_locked: Arc::clone(&hook_locked),
                    reentered: Arc::clone(&hook_reentered),
                });
            }
            _ => {}
        });
        let _ = t_admitted.swept(&t_clock, t0 + Duration::from_secs(1));

        let td_admitted = Arc::clone(&t_admitted);
        let td_clock = Arc::clone(&t_clock);
        // Register TEARDOWN_SWEEP second, before LOAD_PAYS is first touched on this thread.
        TEARDOWN_SWEEP.with(|slot| {
            *slot.borrow_mut() = Some(TeardownSweep(Some(Box::new(move || {
                t_ran.store(true, SeqCst);
                t_destroyed.store(super::super::LOAD_PAYS.try_with(|_| ()).is_err(), SeqCst);
                let _ = td_admitted.swept(&td_clock, t0 + Duration::from_secs(4));
                drop(hook);
            }))));
        });

        // Touch LOAD_PAYS last so LIFO TLS teardown destroys LOAD_PAYS before TEARDOWN_SWEEP.
        phase.store(0, SeqCst);
        let _ = t_admitted.swept(&t_clock, t0 + Duration::from_secs(2));
        phase.store(1, SeqCst);
        let _ = t_admitted.swept(&t_clock, t0 + Duration::from_secs(3));
        phase.store(2, SeqCst);
    })
    .join()
    .expect("teardown thread must exit without panicking or deadlocking");

    assert!(
        teardown_ran.load(SeqCst),
        "TLS destructor must execute during thread teardown"
    );
    assert!(
        load_pays_destroyed.load(SeqCst),
        "LOAD_PAYS TLS must already be destroyed before the teardown sweep runs"
    );
    assert!(
        load_panicked.load(SeqCst),
        "teardown sweep must trigger the live-load panic"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "teardown sweep after LOAD_PAYS destruction must not drop panic payload while kept is locked"
    );
    assert_eq!(reentered.load(SeqCst), 0);
    assert!(!admitted.kept.is_locked());
}

#[test]
fn nested_load_defer_only_drains_live_load_payload_on_outermost_exit() {
    for panic_url in [url_of(0), url_of(1)] {
        let mut outer = Admitted::new(1);
        outer.admit(
            "outer",
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)],
            COUNT_ONLY,
            [0],
        );
        let outer = Arc::new(outer);
        let outer_limits = outer.load_limits(0, MODEL).expect("outer");

        let mut inner = Admitted::new(1);
        inner.admit(
            "inner",
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)],
            COUNT_ONLY,
            [0],
        );
        let inner = Arc::new(inner);
        let inner_limits = inner.load_limits(0, MODEL).expect("inner");

        let clock = Arc::new(DecisionClock::new());
        let t0 = Instant::now();

        let w0 = ready_worker(&url_of(0), MODEL);
        let outer_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let outer_ids = [worker_id(&*w0)];
        outer.staffed(
            &outer_limits,
            0,
            (&outer_workers, &outer_ids, None),
            None,
            &clock,
            t0,
        );

        let w1 = ready_worker(&url_of(1), MODEL);
        let inner_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
        let inner_ids = [worker_id(&*w1)];
        inner.staffed(
            &inner_limits,
            0,
            (&inner_workers, &inner_ids, None),
            None,
            &clock,
            t0,
        );

        let armed = Arc::new(AtomicBool::new(true));
        let panicked = Arc::new(AtomicBool::new(false));
        let saw_locked = Arc::new(AtomicBool::new(false));
        let reentered = Arc::new(AtomicUsize::new(0));

        let hook_url = panic_url.clone();
        let hook_outer = Arc::clone(&outer);
        let hook_clock = Arc::clone(&clock);
        let hook_armed = Arc::clone(&armed);
        let hook_panicked = Arc::clone(&panicked);
        let hook_locked = Arc::clone(&saw_locked);
        let hook_reentered = Arc::clone(&reentered);
        let _hook = on_worker_load(move |worker| {
            if worker.url() == hook_url && hook_armed.swap(false, SeqCst) {
                hook_panicked.store(true, SeqCst);
                panic_any(ReenterOnDrop {
                    admitted: Arc::clone(&hook_outer),
                    clock: Arc::clone(&hook_clock),
                    at: t0 + Duration::from_secs(2),
                    armed: Arc::clone(&hook_armed),
                    saw_locked: Arc::clone(&hook_locked),
                    reentered: Arc::clone(&hook_reentered),
                });
            }
        });

        let mut callback_ran = 0usize;
        outer.uses(|_| {
            callback_ran += 1;
            drop(inner.swept(&clock, t0 + Duration::from_secs(1)));
            assert!(
                !saw_locked.load(SeqCst),
                "{panic_url}: inner LoadDefer exit must not drain payload while outer kept is locked"
            );
            assert_eq!(
                reentered.load(SeqCst),
                0,
                "{panic_url}: payload must stay deferred until outer LoadDefer exits"
            );
        });

        assert_eq!(callback_ran, 1);
        assert!(
            panicked.load(SeqCst),
            "{panic_url}: nested live-load panic must fire"
        );
        assert!(
            !saw_locked.load(SeqCst),
            "{panic_url}: payload must not drop while outer kept is locked"
        );
        assert_eq!(
            reentered.load(SeqCst),
            1,
            "{panic_url}: outermost LoadDefer exit must drop payload and re-enter outer once"
        );
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn open_expired_worker_panic_closes_free_capacity_for_pair_book_and_recovers_after_heal() {
    for panic_bit in [PANIC_ROUTING_STATE, PANIC_STATUS] {
        let registry = Arc::new(WorkerRegistry::new());
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let prefill = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0]));
        let decode = panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1]));
        assert!(registry.register(Arc::clone(&prefill)).is_some());
        assert!(registry.register(Arc::clone(&decode)).is_some());
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(0), t0);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(10), t0);
        monitor.flush_pushed_for_test();
        let initial = monitor.load_snapshot();

        let mut admitted = Admitted::new(1);
        let rule_p = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..expiring_queued_and_sent(&mut admitted, 5.0)
        };
        let rule_d = LoadLimitRule {
            role: "decode",
            index: 0,
            pool: 1,
            ..queued_and_sent(5.0)
        };
        admitted.admit(
            "pair",
            (i32::MIN, -1),
            vec![rule_p, rule_d],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let limits = admitted.load_limits(0, MODEL).expect("pair");
        let p_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let d_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let p_ids = [worker_id(&*prefill)];
        let d_ids = [worker_id(&*decode)];
        admitted.staffed(
            &limits,
            0,
            (&p_list, &p_ids, None),
            Some(&initial),
            &clock,
            t0,
        );
        admitted.staffed(
            &limits,
            1,
            (&d_list, &d_ids, None),
            Some(&initial),
            &clock,
            t0,
        );
        assert_eq!(admitted.reported(&initial, &clock, t0), 0);
        assert!(!limits.open(), "decode starts overloaded");
        assert!(!limits.book(Part::default(), FIRST | DECODES));

        let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(0), t_exp);
        monitor.flush_pushed_for_test();
        let post_exp = monitor.load_snapshot();
        if panic_bit == PANIC_STATUS {
            prefill.set_status(WorkerStatus::NotReady);
        }
        masks[0].store(panic_bit, SeqCst);
        assert_eq!(admitted.reported(&post_exp, &clock, t_exp), 1);

        assert!(
            !limits.open(),
            "bit={panic_bit}: expired panicking prefill must close pair latch"
        );
        assert!(
            !limits.book(Part::default(), FIRST | DECODES),
            "bit={panic_bit}: pair book must refuse expired panicking prefill capacity"
        );
        let verdicts = admitted.verdicts(&limits, Some(-100));
        assert_eq!(
            verdicts.overloaded(Role::Prefill, (p_ids[0], 0)),
            Some(true)
        );
        assert_eq!(
            verdicts.overloaded(Role::Decode, (d_ids[0], 0)),
            Some(false)
        );
        let mut uses = Vec::new();
        admitted.uses(|u| uses.push((u.used, u.workers)));
        assert_eq!(uses, [(0.0, 0), (0.0, 1)]);
        assert_eq!(
            admitted.refresh(&clock, t_exp + Duration::from_secs(1)),
            (false, 0)
        );
        assert_restating_even(&admitted, &limits, 0, &p_ids);
        assert_restating_even(&admitted, &limits, 1, &d_ids);

        // Fresh report arriving while still panicking stays unbookable until upkeep heals it.
        let t_fresh = t_exp + Duration::from_secs(2);
        let fresh = queued_snapshot(&[(0, 0), (1, 0)], t_fresh);
        assert_eq!(admitted.reported(&fresh, &clock, t_fresh), 1);
        assert!(!limits.book(Part::default(), FIRST | DECODES));

        masks[0].store(0, SeqCst);
        prefill.set_status(WorkerStatus::Ready);
        assert_eq!(
            admitted.swept(&clock, t_fresh + Duration::from_secs(1)).1,
            0
        );
        assert!(
            limits.open(),
            "bit={panic_bit}: healed prefill must reopen pair"
        );
        assert!(limits.book(Part::default(), FIRST | DECODES));
        limits.unbook(FIRST | DECODES);
        let mut healed_uses = Vec::new();
        admitted.uses(|u| healed_uses.push((u.used, u.workers)));
        assert_eq!(healed_uses, [(0.0, 1), (0.0, 1)]);

        // Re-armed expiry closes prefill again once the healed report ages out.
        assert_eq!(
            admitted.refresh(&clock, t_fresh + MAX_AGE + Duration::from_secs(1)),
            (false, 0)
        );
        assert!(!limits.open());
        assert!(!limits.book(Part::default(), FIRST | DECODES));
    }
}

#[test]
fn expired_signal_panic_with_mixed_rules_and_staggered_ages_preserves_unexpired_rules() {
    let fast = SignalColumn::new("fast", "tokens", 0, Some(2_000));
    let slow = SignalColumn::new("slow", "tokens", 1, Some(60_000));
    let cols = [fast.clone(), slow.clone()];
    let mut admitted = Admitted::new(2);
    admitted.name_signals(&cols);

    let rule_fast = LoadLimitRule {
        signals: Box::from([(fast.clone(), 1.0)]),
        ..queued_and_sent(50.0)
    };
    let rule_slow = LoadLimitRule {
        index: 1,
        signals: Box::from([(slow, 1.0)]),
        ..queued_and_sent(50.0)
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule_non_aged = LoadLimitRule {
        index: 2,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let rule_cap_fast = LoadLimitRule {
        index: 3,
        capacity: Some(OwnLimit::Signal(fast)),
        rest: 100,
        ..load_limit(&[(QUEUED, 1.0)], 1.0, None)
    };
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![rule_fast, rule_slow, rule_non_aged, rule_cap_fast],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [1],
    );
    let mixed = admitted.load_limits(0, MODEL).expect("mixed");
    let plain = admitted.load_limits(1, MODEL).expect("plain");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
    report.sampled_at = Some(t0);
    report.loads[0].values = vec![
        NamedValue {
            name: "fast".into(),
            unit: "tokens".into(),
            value: 10.0,
            age_ms: None,
        },
        NamedValue {
            name: "slow".into(),
            unit: "tokens".into(),
            value: 2.0,
            age_ms: None,
        },
    ];
    let snap = LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)]);
    admitted.staffed(&mixed, 0, (&list, &ids, None), Some(&snap), &clock, t0);
    admitted.staffed(&plain, 0, (&list, &ids, None), Some(&snap), &clock, t0);
    assert!(mixed.open());
    assert!(plain.open());

    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.workers)));
        out
    };
    assert_eq!(
        uses_of(&admitted),
        [(11.0, 1), (3.0, 1), (0.0, 1), (1.0, 1), (1.0, 1)]
    );

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(3)),
        (false, 1)
    );
    assert!(!mixed.open());
    assert!(!mixed.book(Part::default(), FIRST));
    assert!(plain.open(), "non-aged admission stays open");
    assert_eq!(
        uses_of(&admitted),
        [(0.0, 0), (3.0, 1), (0.0, 1), (0.0, 0), (1.0, 1)],
        "only fast aged rules expire at 3s while slow and non-aged rules stay counted"
    );
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(30)),
        (false, 0)
    );

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(61)),
        (false, 1)
    );
    assert_eq!(
        uses_of(&admitted),
        [(0.0, 0), (0.0, 0), (0.0, 1), (0.0, 0), (1.0, 1)],
        "slow aged rule expires on time at 61s while non-aged rules stay counted"
    );
    assert!(plain.open());
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(62)),
        (false, 0)
    );

    // Unapplied newer report arriving at/after expiry must not preserve expired open capacity.
    let mut unapplied = Admitted::new(1);
    let exp_rule = expiring_queued_and_sent(&mut unapplied, 5.0);
    unapplied.admit("unapplied", (i32::MIN, -1), vec![exp_rule], COUNT_ONLY, [0]);
    let lim2 = unapplied.load_limits(0, MODEL).expect("unapplied");
    let mask2 = Arc::new(AtomicU8::new(0));
    let w2 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask2));
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    let ids2 = [worker_id(&*w2)];
    let open0 = queued_snapshot(&[(0, 0)], t0);
    unapplied.staffed(&lim2, 0, (&list2, &ids2, None), Some(&open0), &clock, t0);
    assert!(lim2.open());

    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    let over_fresh = queued_snapshot(&[(0, 10)], t_exp);
    mask2.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(unapplied.reported(&over_fresh, &clock, t_exp), 1);
    assert!(!lim2.open());
    assert!(!lim2.book(Part::default(), FIRST));
    assert_eq!(uses_of(&unapplied), [(0.0, 0)]);

    mask2.store(0, SeqCst);
    assert_eq!(unapplied.swept(&clock, t_exp + Duration::from_secs(1)).1, 0);
    assert!(!lim2.open());
    assert_eq!(uses_of(&unapplied), [(10.0, 1)]);
}

#[test]
fn expired_signal_panic_in_metadata_restated_of_and_sized_queue_closes_capacity() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    // Case A: metadata() panic in running_window while worker stays Ready.
    let mask_a = Arc::new(AtomicU8::new(0));
    let wa = panicking_worker(0, Some(4), Arc::clone(&mask_a));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let ids_a = [worker_id(&*wa)];
    let mut adm_a = Admitted::new(2);
    let tally_a = Arc::new(DispatchCredit::new(SentSettings::default()));
    let win_rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(
            &[(RUNNING, 1.0), (CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally_a),
        )
    };
    let exp_rule = expiring_queued_and_sent(&mut adm_a, 5.0);
    adm_a.admit("win", (i32::MIN, -1), vec![win_rule], COUNT_ONLY, [0]);
    adm_a.admit("exp", (i32::MIN, -1), vec![exp_rule], COUNT_ONLY, [1]);
    let lim_win = adm_a.load_limits(0, MODEL).expect("win");
    let lim_exp = adm_a.load_limits(1, MODEL).expect("exp");
    let mut rep_a = one_rank_load_reqs_only(0, 0.0, 0.0);
    rep_a.sampled_at = Some(t0);
    rep_a.loads[0].num_running_reqs = 1;
    rep_a.loads[0].max_running_requests = 0;
    rep_a.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let snap_a = LoadSnapshot::from_loads_for_test(vec![(url_of(0), rep_a)]);
    adm_a.staffed(
        &lim_win,
        0,
        (&list_a, &ids_a, None),
        Some(&snap_a),
        &clock,
        t0,
    );
    adm_a.staffed(
        &lim_exp,
        0,
        (&list_a, &ids_a, None),
        Some(&snap_a),
        &clock,
        t0,
    );
    assert!(lim_win.open());
    assert!(lim_exp.open());

    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    mask_a.store(PANIC_METADATA, SeqCst);
    assert_eq!(adm_a.refresh(&clock, t_exp), (false, 1));
    assert!(!lim_exp.open());
    assert!(!lim_exp.book(Part::default(), FIRST));
    assert_eq!(
        adm_a
            .verdicts(&lim_exp, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );
    assert_eq!(
        adm_a.refresh(&clock, t_exp + Duration::from_secs(1)),
        (false, 0)
    );
    assert_restating_even(&adm_a, &lim_exp, 0, &ids_a);

    // Case B: restated_of on a pair when prefill's expired aged signal panics while decode reopens.
    let mask_b = Arc::new(AtomicU8::new(0));
    let prefill = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask_b));
    let decode = ready_worker(&url_of(1), MODEL);
    let p_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let d_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let p_ids = [worker_id(&*prefill)];
    let d_ids = [worker_id(&*decode)];
    let mut adm_b = Admitted::new(1);
    let rule_p = LoadLimitRule {
        role: "prefill",
        pool: 0,
        ..expiring_queued_and_sent(&mut adm_b, 5.0)
    };
    let rule_d = LoadLimitRule {
        role: "decode",
        pool: 1,
        ..queued_and_sent(5.0)
    };
    adm_b.admit(
        "pair",
        (i32::MIN, -1),
        vec![rule_p, rule_d],
        COUNT_ONLY,
        [0],
    );
    let lim_b = adm_b.load_limits(0, MODEL).expect("pair");
    let snap_b = queued_snapshot(&[(0, 0), (1, 0)], t0);
    adm_b.staffed(
        &lim_b,
        0,
        (&p_list, &p_ids, None),
        Some(&snap_b),
        &clock,
        t0,
    );
    adm_b.staffed(
        &lim_b,
        1,
        (&d_list, &d_ids, None),
        Some(&snap_b),
        &clock,
        t0,
    );
    decode.set_status(WorkerStatus::NotReady);
    adm_b.swept(&clock, t0 + Duration::from_secs(1));
    assert!(!lim_b.open());

    decode.set_status(WorkerStatus::Ready);
    mask_b.store(PANIC_ROUTING_STATE, SeqCst);
    let target = Target {
        id: p_ids[0],
        dp_rank: 0,
        pair: Some(Pair {
            decode_id: d_ids[0],
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert_eq!(adm_b.restated_of(&target, &clock, t_exp).1, 1);
    assert!(!lim_b.open());
    assert!(!lim_b.book(Part::default(), FIRST | DECODES));
    assert_eq!(
        adm_b.refresh(&clock, t_exp + Duration::from_secs(1)),
        (false, 0)
    );
    assert_restating_even(&adm_b, &lim_b, 0, &p_ids);

    // Case C: sized queue with request terms closes free, fits, measure, and request verdicts.
    let mask_c = Arc::new(AtomicU8::new(0));
    let wc = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask_c));
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    let ids_c = [worker_id(&*wc)];
    let mut adm_c = Admitted::new(1);
    let sized_rule = LoadLimitRule {
        request_terms: RequestTerms {
            prompt: 1.0,
            output: 0.0,
        },
        ..expiring_queued_and_sent(&mut adm_c, 100.0)
    };
    adm_c.admit(
        "sized",
        (i32::MIN, -1),
        vec![sized_rule],
        sizing(Hold {
            enforce: true,
            ..COUNT_ONLY
        }),
        [0],
    );
    let lim_c = adm_c.load_limits(0, MODEL).expect("sized");
    let snap_c = queued_snapshot(&[(0, 0)], t0);
    adm_c.staffed(
        &lim_c,
        0,
        (&list_c, &ids_c, None),
        Some(&snap_c),
        &clock,
        t0,
    );
    let asked = Part {
        tokens: 10,
        uncached: 0,
        output: 0,
    };
    assert!(lim_c.open());
    assert!(lim_c.fits(asked, FIRST));
    assert_ne!(lim_c.measure(0), Measure::FULL);

    mask_c.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(adm_c.refresh(&clock, t_exp), (false, 1));
    assert!(!lim_c.open());
    assert!(!lim_c.book(asked, FIRST));
    assert!(!lim_c.fits(asked, FIRST));
    assert_eq!(lim_c.measure(0), Measure::FULL);
    assert_eq!(
        adm_c
            .verdicts(&lim_c, Some(-100))
            .for_request(10, 0)
            .overloaded(Role::Single, (ids_c[0], 0)),
        Some(true)
    );
    assert_restating_even(&adm_c, &lim_c, 0, &ids_c);
}

#[test]
fn targeted_restate_recovery_after_parked_expiry_rearms_deadline_and_index() {
    let held = SignalColumn::new("held", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        signals: Box::from([(held, 1.0)]),
        ..queued_and_sent(5.0)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let open0 = queued_snapshot(&[(0, 0)], t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&open0), &clock, t0);
    assert!(limits.open());

    let t90 = t0 + Duration::from_millis(90);
    let fresh90 = queued_snapshot(&[(0, 0)], t90);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&fresh90, &clock, t90), 1);
    assert!(limits.open());

    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    let t101 = t0 + Duration::from_millis(101);
    assert_eq!(admitted.restated_of(&target, &clock, t101), (false, 1));
    assert!(!limits.open());
    assert!(!limits.book(Part::default(), FIRST));

    mask.store(0, SeqCst);
    let t110 = t0 + Duration::from_millis(110);
    assert_eq!(admitted.restated_of(&target, &clock, t110), (false, 0));
    assert!(limits.open());
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(uses, [(0.0, 1)]);

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_millis(180)),
        (false, 0)
    );
    assert!(limits.open());

    let t191 = t0 + Duration::from_millis(191);
    assert_eq!(admitted.refresh(&clock, t191), (false, 0));
    assert!(
        !limits.open(),
        "reopened sample from targeted restate must expire after its max_age"
    );
    assert!(!limits.book(Part::default(), FIRST));
    let mut expired_uses = Vec::new();
    admitted.uses(|u| expired_uses.push((u.used, u.workers)));
    assert_eq!(expired_uses, [(0.0, 0)]);
}

#[test]
fn failed_publication_before_fast_expiry_keeps_fresh_slow_rule_counted_until_own_deadline() {
    let fast = SignalColumn::new("fast", "tokens", 0, Some(2_000));
    let slow = SignalColumn::new("slow", "tokens", 1, Some(60_000));
    let cols = [fast.clone(), slow.clone()];
    let mut admitted = Admitted::new(2);
    admitted.name_signals(&cols);

    let rule_fast = LoadLimitRule {
        signals: Box::from([(fast, 1.0)]),
        ..queued_and_sent(50.0)
    };
    let rule_slow = LoadLimitRule {
        signals: Box::from([(slow, 1.0)]),
        ..queued_and_sent(50.0)
    };
    admitted.admit("fast_adm", (i32::MIN, -1), vec![rule_fast], COUNT_ONLY, [0]);
    admitted.admit("slow_adm", (i32::MIN, -1), vec![rule_slow], COUNT_ONLY, [1]);
    let fast_lim = admitted.load_limits(0, MODEL).expect("fast_adm");
    let slow_lim = admitted.load_limits(1, MODEL).expect("slow_adm");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_at = |fast_v: f64, slow_v: f64, at: Instant| {
        let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![
            NamedValue {
                name: "fast".into(),
                unit: "tokens".into(),
                value: fast_v,
                age_ms: None,
            },
            NamedValue {
                name: "slow".into(),
                unit: "tokens".into(),
                value: slow_v,
                age_ms: None,
            },
        ];
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };
    let initial = snap_at(10.0, 2.0, t0);
    admitted.staffed(
        &fast_lim,
        0,
        (&list, &ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    admitted.staffed(
        &slow_lim,
        0,
        (&list, &ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    assert!(fast_lim.open());
    assert!(slow_lim.open());

    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.workers)));
        out
    };
    assert_eq!(uses_of(&admitted), [(11.0, 1), (3.0, 1)]);

    let t1 = t0 + Duration::from_secs(1);
    let fresh = snap_at(4.0, 5.0, t1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&fresh, &clock, t1), 1);

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(3)),
        (false, 1)
    );
    assert!(!fast_lim.open());
    assert!(!fast_lim.book(Part::default(), FIRST));
    assert!(
        slow_lim.open(),
        "60s admission must stay open when 2s signal expires after a failed publication"
    );
    assert_eq!(
        uses_of(&admitted),
        [(0.0, 0), (3.0, 1)],
        "only the due 2s rule expires while the 60s rule keeps its applied value"
    );

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(30)),
        (false, 0)
    );
    assert!(slow_lim.open());
    assert_eq!(uses_of(&admitted), [(0.0, 0), (3.0, 1)]);

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(61)),
        (false, 1)
    );
    assert!(
        !slow_lim.open(),
        "60s admission must expire once its own applied deadline passes"
    );
    assert!(!slow_lim.book(Part::default(), FIRST));
    assert_eq!(uses_of(&admitted), [(0.0, 0), (0.0, 0)]);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(62)),
        (false, 0)
    );
}

#[test]
fn guard_drop_recovery_from_uncounted_expiry_signals_waiter_wake_on_unsized_pool() {
    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let open0 = queued_snapshot(&[(0, 0)], t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&open0), &clock, t0);
    assert!(limits.open());

    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    let fresh_open = queued_snapshot(&[(0, 0)], t_exp);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&fresh_open, &clock, t_exp), 1);
    assert!(!limits.open());

    limits.waits(true);
    mask.store(0, SeqCst);
    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    assert_eq!(
        admitted.restated_of(&target, &clock, t_exp + Duration::from_millis(10)),
        (true, 0),
        "clearing an uncounted bit on an unsized pool with WAITS set must signal a wake"
    );
    assert!(limits.book(Part::default(), FIRST));
    limits.unbook(FIRST);

    let t_exp2 = t_exp + MAX_AGE + Duration::from_secs(1);
    let fresh_over = queued_snapshot(&[(0, 10)], t_exp2);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&fresh_over, &clock, t_exp2), 1);
    mask.store(0, SeqCst);
    assert_eq!(
        admitted.restated_of(&target, &clock, t_exp2 + Duration::from_millis(10)),
        (false, 0),
        "recovering to an overloaded worker must not signal a spurious wake"
    );
    assert!(!limits.open());
}

#[tokio::test]
async fn withdrawn_worker_panicking_at_expiry_sets_unreported_and_stays_out_of_queue_capacity() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut admitted = Admitted::new(1);
    let rule = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(limits.open());
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&withdrawn, &clock, t_exp), 1);

    assert!(!limits.open());
    assert!(!limits.book(Part::default(), FIRST));
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(uses, [(0.0, 0)]);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false),
        "withdrawn worker panicking at expiry must set UNREPORTED so standing does not veto it"
    );

    mask.store(0, SeqCst);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );
    assert_eq!(admitted.swept(&clock, t_exp + Duration::from_secs(1)).1, 0);
    assert!(!limits.open());
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );

    monitor.stop().await;
    server.abort_all();
}

#[test]
fn restated_of_added_keeps_expiry_update_local_without_draining_stale_entries() {
    let held = SignalColumn::new("held", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        signals: Box::from([(held, 1.0)]),
        ..queued_and_sent(5.0)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let masks = [
        Arc::new(AtomicU8::new(0)),
        Arc::new(AtomicU8::new(0)),
        Arc::new(AtomicU8::new(0)),
        Arc::new(AtomicU8::new(0)),
    ];
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&masks[0]));
    let w1 = panicking_reads(ready_worker(&url_of(1), MODEL), Arc::clone(&masks[1]));
    let stale_a = panicking_reads(ready_worker(&url_of(2), MODEL), Arc::clone(&masks[2]));
    let stale_b = panicking_reads(ready_worker(&url_of(3), MODEL), Arc::clone(&masks[3]));
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let all: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&stale_a),
        Arc::clone(&stale_b),
    ]);
    let all_ids: Vec<_> = all.iter().map(|w| worker_id(&**w)).collect();
    let snap_stale = queued_snapshot(&[(2, 0), (3, 0)], t0);
    admitted.staffed(
        &limits,
        0,
        (&all, &all_ids, None),
        Some(&snap_stale),
        &clock,
        t0,
    );
    let stale_entries: Vec<_> = {
        let kept = admitted.kept.lock();
        kept.expiries
            .iter()
            .copied()
            .filter(|(_, key)| *key == (all_ids[2], 0) || *key == (all_ids[3], 0))
            .collect()
    };
    assert_eq!(stale_entries.len(), 2);

    // Drop the old list and re-staff with only w0 and w1 so stale_a/stale_b retire while
    // Update::Join leaves their expiry entries for background sweep cleanup.
    drop(all);
    let live: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let live_ids = [worker_id(&*w0), worker_id(&*w1)];
    let t20 = t0 + Duration::from_millis(20);
    let snap_w0 = queued_snapshot(&[(0, 0)], t20);
    admitted.staffed(
        &limits,
        0,
        (&live, &live_ids, None),
        Some(&snap_w0),
        &clock,
        t20,
    );
    let t60 = t0 + Duration::from_millis(60);
    let snap_w1 = queued_snapshot(&[(1, 0)], t60);
    assert_eq!(admitted.reported(&snap_w1, &clock, t60), 0);

    let before_stale: usize = {
        let kept = admitted.kept.lock();
        stale_entries
            .iter()
            .filter(|entry| kept.expiries.contains(entry))
            .count()
    };
    assert_eq!(
        before_stale, 2,
        "retired entries must still sit in expiries before guard acquisition"
    );

    masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    let target = Target {
        id: live_ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    let t121 = t0 + Duration::from_millis(121);
    assert_eq!(
        admitted.restated_of_added(&target, &clock, t121),
        (false, 1)
    );

    let after_stale: usize = {
        let kept = admitted.kept.lock();
        stale_entries
            .iter()
            .filter(|entry| kept.expiries.contains(entry))
            .count()
    };
    assert_eq!(
        after_stale, 2,
        "restated_of_added must not drain unrelated stale expiry entries under the lock"
    );

    let t161 = t0 + Duration::from_millis(161);
    assert_eq!(admitted.refresh(&clock, t161), (false, 0));
    assert!(!limits.open());
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(uses, [(0.0, 0)]);

    masks[0].store(0, SeqCst);
    assert_eq!(admitted.swept(&clock, t0 + Duration::from_secs(2)).1, 0);
    let swept_stale: usize = {
        let kept = admitted.kept.lock();
        stale_entries
            .iter()
            .filter(|entry| kept.expiries.contains(entry))
            .count()
    };
    assert_eq!(swept_stale, 0, "sweep cleans up retired expiry entries");
}

#[tokio::test]
async fn explicit_withdrawal_during_restate_panic_invalidates_all_report_rules_and_keeps_local_rule(
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(1, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].values = vec![
        NamedValue {
            name: "fast".into(),
            unit: "tokens".into(),
            value: 10.0,
            age_ms: None,
        },
        NamedValue {
            name: "slow".into(),
            unit: "tokens".into(),
            value: 2.0,
            age_ms: None,
        },
    ];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.workers)));
        out
    };

    for withdraw_after in [Duration::from_secs(3), Duration::from_secs(1)] {
        mask.store(0, SeqCst);
        let fast = SignalColumn::new("fast", "tokens", 0, Some(2_000));
        let slow = SignalColumn::new("slow", "tokens", 1, Some(60_000));
        let cols = [fast.clone(), slow.clone()];
        let mut admitted = Admitted::new(3);
        admitted.name_signals(&cols);

        let rule_fast = LoadLimitRule {
            signals: Box::from([(fast, 1.0)]),
            ..queued_and_sent(50.0)
        };
        let rule_slow = LoadLimitRule {
            signals: Box::from([(slow, 1.0)]),
            ..queued_and_sent(50.0)
        };
        let local_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule_local = load_limit(&[(CostTerm::SentRequests, 1.0)], 50.0, Some(&local_tally));
        admitted.admit("fast_adm", (i32::MIN, -1), vec![rule_fast], COUNT_ONLY, [0]);
        admitted.admit("slow_adm", (i32::MIN, -1), vec![rule_slow], COUNT_ONLY, [1]);
        admitted.admit(
            "local_adm",
            (i32::MIN, -1),
            vec![rule_local],
            COUNT_ONLY,
            [2],
        );
        let fast_lim = admitted.load_limits(0, MODEL).expect("fast_adm");
        let slow_lim = admitted.load_limits(1, MODEL).expect("slow_adm");
        let local_lim = admitted.load_limits(2, MODEL).expect("local_adm");

        admitted.staffed(&fast_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        admitted.staffed(&slow_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        admitted.staffed(&local_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.reported(&p0, &clock, t0), 0);
        assert!(fast_lim.open());
        assert!(slow_lim.open());
        assert!(local_lim.open());
        assert_eq!(uses_of(&admitted), [(11.0, 1), (3.0, 1), (0.0, 1)]);

        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(
            admitted.reported(&withdrawn, &clock, t0 + withdraw_after),
            1
        );

        assert!(
            !fast_lim.open(),
            "2s admission must close on explicit withdrawal after {withdraw_after:?}"
        );
        assert!(!fast_lim.book(Part::default(), FIRST));
        assert!(
            !slow_lim.open(),
            "60s admission must close immediately on explicit withdrawal after {withdraw_after:?}"
        );
        assert!(
            !slow_lim.book(Part::default(), FIRST),
            "60s admission must not remain bookable after explicit withdrawal"
        );
        assert!(
            local_lim.open(),
            "independent local admission must stay open on report withdrawal"
        );
        assert!(local_lim.book(Part::default(), FIRST));
        local_lim.unbook(FIRST);
        assert_eq!(uses_of(&admitted), [(0.0, 0), (0.0, 0), (0.0, 1)]);
        assert_eq!(
            admitted
                .verdicts(&fast_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(false)
        );
        assert_eq!(
            admitted
                .verdicts(&slow_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(false)
        );
        assert_eq!(
            admitted
                .verdicts(&local_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(false)
        );
    }

    monitor.stop().await;
    server.abort_all();
}

#[test]
fn targeted_expiry_closes_admission_latch_before_publishing_next_deadline() {
    let held = SignalColumn::new("held", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        signals: Box::from([(held, 1.0)]),
        ..queued_and_sent(5.0)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let w0 = ready_worker(&url_of(0), MODEL);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    let open0 = queued_snapshot(&[(0, 0)], t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&open0), &clock, t0);
    assert!(limits.open());

    let t_exp = t0 + Duration::from_millis(101);
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let reader_saw_open = Arc::new(AtomicBool::new(false));
    let saw_due_before_latch = Arc::new(AtomicBool::new(false));

    let reader_admitted = Arc::clone(&admitted);
    let reader_limits = Arc::clone(&limits);
    let reader_clock = Arc::clone(&clock);
    let reader_open = Arc::clone(&reader_saw_open);
    let reader = std::thread::spawn(move || {
        go_rx.recv().expect("start signal");
        let _ = reader_admitted.refresh(&reader_clock, t_exp);
        reader_open.store(reader_limits.open(), SeqCst);
        let _ = done_tx.send(());
    });

    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_due = Arc::clone(&saw_due_before_latch);
    super::at_the_latch(move || {
        let through = hook_admitted.valid_through.load(Acquire);
        hook_due.store(
            through != u64::MAX && hook_clock.micros(t_exp) > through,
            SeqCst,
        );
        go_tx.send(()).expect("wake reader");
        let _ = done_rx.recv_timeout(Duration::from_millis(50));
    });

    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    assert_eq!(admitted.restated_of(&target, &clock, t_exp), (false, 0));
    reader.join().expect("reader finished");

    assert!(
        !reader_saw_open.load(SeqCst),
        "concurrent refresh must not skip kept on u64::MAX and pass a stale open latch"
    );
    assert!(
        saw_due_before_latch.load(SeqCst),
        "valid_through must stay due until latched() closes the admission latch"
    );
    assert!(!limits.open());
    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
}

#[test]
fn capacity_gain_recheck_panic_on_infinite_ceiling_rule_closes_admission() {
    let sig = SignalColumn::new("x", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&sig));

    let rule_finite = LoadLimitRule {
        signals: Box::from([(sig, 1.0)]),
        ..load_limit(
            &[(CostTerm::InFlight, 1.0), (CostTerm::SentTokens, 1.0)],
            2.0,
            None,
        )
    };
    let rule_infinite = LoadLimitRule {
        index: 1,
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![rule_finite, rule_infinite],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let w0 = without_runtime_state(ready_worker(&url_of(0), MODEL));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let _guard = Placed::from(Arc::clone(&w0)).guard(None);

    let snap_at = |at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "x".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };
    let initial = snap_at(t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&initial), &clock, t0);
    assert!(limits.open());
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );

    let t_exp = t0 + Duration::from_millis(101);
    assert_eq!(admitted.refresh(&clock, t_exp), (false, 0));
    assert!(!limits.open());
    assert!(!limits.book(Part::default(), FIRST));

    let in_crossing = Arc::new(AtomicBool::new(false));
    let crossed_reads = Arc::new(AtomicUsize::new(0));
    let armed = Arc::new(AtomicBool::new(true));

    let cross_flag = Arc::clone(&in_crossing);
    super::at_the_crossing(move || {
        cross_flag.store(true, SeqCst);
    });
    let hook_crossing = Arc::clone(&in_crossing);
    let hook_reads = Arc::clone(&crossed_reads);
    let hook_armed = Arc::clone(&armed);
    let _load_hook = on_worker_load(move |_| {
        if hook_crossing.load(SeqCst)
            && hook_armed.load(SeqCst)
            && hook_reads.fetch_add(1, SeqCst) >= 1
        {
            panic_any("infinite-ceiling rule load read panicked during crossed()");
        }
    });

    let t_rec = t0 + Duration::from_millis(110);
    let fresh = snap_at(t_rec);
    assert_eq!(admitted.reported(&fresh, &clock, t_rec), 0);

    assert!(in_crossing.load(SeqCst), "recovery must enter crossed()");
    assert_eq!(
        crossed_reads.load(SeqCst),
        2,
        "rule 0 reads normally and rule 1 panics during crossed()"
    );
    assert!(
        !limits.open(),
        "latched load panic during capacity-gain recheck must close admission"
    );
    assert!(
        !limits.book(Part::default(), FIRST),
        "admission must not remain bookable after latched load panic"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "finite rule must mark worker overloaded after post-turn rejudge"
    );

    armed.store(false, SeqCst);
    let _ = admitted.swept(&clock, t_rec + Duration::from_millis(10));
    assert!(
        limits.open(),
        "sweep must clear load_panicked and reopen admission once load() heals"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );
}

#[test]
fn targeted_restate_recovery_publishes_earlier_deadline_before_opening_latch() {
    let held = SignalColumn::new("held", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        signals: Box::from([(held, 1.0)]),
        ..queued_and_sent(5.0)
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("batch");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    let open0 = queued_snapshot(&[(0, 0)], t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&open0), &clock, t0);
    assert!(limits.open());

    let t90 = t0 + Duration::from_millis(90);
    let fresh90 = queued_snapshot(&[(0, 0)], t90);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&fresh90, &clock, t90), 1);
    assert!(limits.open());

    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    let t101 = t0 + Duration::from_millis(101);
    assert_eq!(admitted.restated_of(&target, &clock, t101), (false, 1));
    assert!(!limits.open());
    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);

    mask.store(0, SeqCst);
    let t189 = t0 + Duration::from_millis(189);
    let t191 = t0 + Duration::from_millis(191);
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let reader_saw_open = Arc::new(AtomicBool::new(false));
    let saw_deadline_at_open = Arc::new(AtomicBool::new(false));

    let reader_admitted = Arc::clone(&admitted);
    let reader_limits = Arc::clone(&limits);
    let reader_clock = Arc::clone(&clock);
    let reader_open = Arc::clone(&reader_saw_open);
    let reader = std::thread::spawn(move || {
        go_rx.recv().expect("start signal");
        let _ = reader_admitted.refresh(&reader_clock, t191);
        reader_open.store(reader_limits.open(), SeqCst);
        let _ = done_tx.send(());
    });

    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_deadline = Arc::clone(&saw_deadline_at_open);
    super::after_the_latch(move || {
        let through = hook_admitted.valid_through.load(Acquire);
        hook_deadline.store(
            through != u64::MAX && hook_clock.micros(t191) > through,
            SeqCst,
        );
        go_tx.send(()).expect("wake reader");
        let _ = done_rx.recv_timeout(Duration::from_millis(50));
    });

    assert_eq!(admitted.restated_of(&target, &clock, t189), (false, 0));
    reader.join().expect("reader finished");

    assert!(
        !reader_saw_open.load(SeqCst),
        "concurrent 191 ms refresh must not skip 190 ms expiry on u64::MAX after latch opens"
    );
    assert!(
        saw_deadline_at_open.load(SeqCst),
        "shorter 190 ms deadline must be published before latched() opens the admission latch"
    );
    assert!(!limits.open());
    assert!(!limits.book(Part::default(), FIRST));
}

#[tokio::test]
async fn explicit_withdrawal_during_restate_panic_invalidates_report_running_window_rule() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .label("max_running_requests", "1")
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 8;
    initial_report.loads[0].values = vec![NamedValue {
        name: "sig".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );
    let mut no_win_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    no_win_report.sampled_at = Some(t0);
    no_win_report.loads[0].dp_rank = 1;
    no_win_report.loads[0].max_running_requests = 0;
    no_win_report.loads[0].values = vec![NamedValue {
        name: "sig".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p_reg = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), no_win_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&sig));
    let rule_window = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let rule_signal = LoadLimitRule {
        signals: Box::from([(sig, 1.0)]),
        ..load_limit(&[], 5.0, None)
    };
    admitted.admit(
        "win_adm",
        (i32::MIN, -1),
        vec![rule_window],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "sig_adm",
        (i32::MIN, -1),
        vec![rule_signal],
        COUNT_ONLY,
        [1],
    );
    let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
    let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let guard = Placed::from(Arc::clone(&worker)).guard(None);
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };

    admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(win_lim.open());
    assert!(win_lim.book(Part::default(), FIRST));
    win_lim.unbook(FIRST);
    assert_eq!(uses_of(&admitted), [(1.0, 8.0, 1), (0.0, 5.0, 1)]);

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1
    );

    mask.store(0, SeqCst);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_millis(101)),
        (false, 0)
    );
    assert!(
        !win_lim.open(),
        "withdrawn report window 8 must not keep candidate.in_flight admission open"
    );
    assert!(
        !win_lim.book(Part::default(), FIRST),
        "withdrawn report window 8 must not remain bookable after withdrawal and 101 ms refresh"
    );
    assert_eq!(
        admitted
            .verdicts(&win_lim, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(true)
    );

    assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
    assert_eq!(uses_of(&admitted), [(1.0, 1.0, 1), (0.0, 0.0, 0)]);
    assert!(!win_lim.open());
    assert!(!win_lim.book(Part::default(), FIRST));
    assert_eq!(
        admitted
            .verdicts(&win_lim, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(true)
    );

    drop(guard);
    let target = Target {
        id: ids[0],
        dp_rank: 1,
        ..Target::default()
    };
    assert_eq!(
        admitted.restated_of(&target, &clock, t0 + Duration::from_millis(103)),
        (false, 0)
    );
    assert!(win_lim.open());
    assert!(win_lim.book(Part::default(), FIRST));
    win_lim.unbook(FIRST);
    assert_eq!(uses_of(&admitted), [(0.0, 1.0, 1), (0.0, 0.0, 0)]);

    let sig_reg = SignalColumn::new("sig", "tokens", 0, Some(100));
    let mut adm_reg = Admitted::new(2);
    adm_reg.name_signals(std::slice::from_ref(&sig_reg));
    adm_reg.admit(
        "win_adm",
        (i32::MIN, -1),
        vec![LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        }],
        COUNT_ONLY,
        [0],
    );
    adm_reg.admit(
        "sig_adm",
        (i32::MIN, -1),
        vec![LoadLimitRule {
            signals: Box::from([(sig_reg, 1.0)]),
            ..load_limit(&[], 5.0, None)
        }],
        COUNT_ONLY,
        [1],
    );
    let win_reg = adm_reg.load_limits(0, MODEL).expect("win_adm");
    let sig_reg_lim = adm_reg.load_limits(1, MODEL).expect("sig_adm");
    adm_reg.staffed(&win_reg, 0, (&list, &ids, None), Some(&p_reg), &clock, t0);
    adm_reg.staffed(
        &sig_reg_lim,
        0,
        (&list, &ids, None),
        Some(&p_reg),
        &clock,
        t0,
    );
    assert_eq!(adm_reg.reported(&p_reg, &clock, t0), 0);
    assert_eq!(uses_of(&adm_reg), [(0.0, 1.0, 1), (0.0, 5.0, 1)]);

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        adm_reg.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1
    );
    assert!(
        win_reg.open(),
        "running-window rule already using registration label must stay open on withdrawal"
    );
    assert!(win_reg.book(Part::default(), FIRST));
    win_reg.unbook(FIRST);
    assert_eq!(uses_of(&adm_reg), [(0.0, 1.0, 1), (0.0, 0.0, 0)]);

    mask.store(0, SeqCst);
    monitor.stop().await;
    server.abort_all();
}

#[test]
fn targeted_restate_recovery_publishes_earlier_deadline_before_raising_free() {
    let setup = |book_before_expiry: bool| {
        let held = SignalColumn::new("held", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&held));
        let rule = LoadLimitRule {
            signals: Box::from([(held, 1.0)]),
            ..queued_and_sent(5.0)
        };
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![rule],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let admitted = Arc::new(admitted);
        let limits = admitted.load_limits(0, MODEL).expect("batch");
        let mask = Arc::new(AtomicU8::new(0));
        let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let ids = [worker_id(&*w0)];
        let clock = Arc::new(DecisionClock::new());
        let t0 = Instant::now();
        let open0 = queued_snapshot(&[(0, 0)], t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&open0), &clock, t0);
        assert!(limits.open());
        if book_before_expiry {
            assert!(limits.book(Part::default(), FIRST));
        }

        let t90 = t0 + Duration::from_millis(90);
        let fresh90 = queued_snapshot(&[(0, 0)], t90);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&fresh90, &clock, t90), 1);

        let target = Target {
            id: ids[0],
            dp_rank: 0,
            ..Target::default()
        };
        let t101 = t0 + Duration::from_millis(101);
        assert_eq!(admitted.restated_of(&target, &clock, t101), (false, 1));
        assert!(!limits.open());
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
        (admitted, limits, mask, clock, t0, target)
    };

    // Case 1: Room::arrives path while latch is still closed right after Since::restated raises free.
    {
        let arrives = |lim: &LoadLimits| {
            let level = lim.hold().entries.level_of(-100);
            lim.candidate(Under {
                part: Part::default(),
                level,
            }) && lim.pass_first()
        };
        let (admitted, limits, mask, clock, t0, target) = setup(false);
        mask.store(0, SeqCst);
        let t189 = t0 + Duration::from_millis(189);
        let t191 = t0 + Duration::from_millis(191);
        let (go_tx, go_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let reader_arrived = Arc::new(AtomicBool::new(false));
        let saw_deadline = Arc::new(AtomicBool::new(false));
        let latch_still_closed = Arc::new(AtomicBool::new(false));

        let reader_admitted = Arc::clone(&admitted);
        let reader_limits = Arc::clone(&limits);
        let reader_clock = Arc::clone(&clock);
        let reader_flag = Arc::clone(&reader_arrived);
        let reader = std::thread::spawn(move || {
            go_rx.recv().expect("start signal");
            let _ = reader_admitted.refresh(&reader_clock, t191);
            let arrived = arrives(&reader_limits);
            reader_flag.store(arrived, SeqCst);
            let _ = done_tx.send(());
        });

        let hook_admitted = Arc::clone(&admitted);
        let hook_limits = Arc::clone(&limits);
        let hook_clock = Arc::clone(&clock);
        let hook_deadline = Arc::clone(&saw_deadline);
        let hook_closed = Arc::clone(&latch_still_closed);
        super::after_restated(move || {
            let through = hook_admitted.valid_through.load(Acquire);
            hook_deadline.store(
                through != u64::MAX && hook_clock.micros(t191) > through,
                SeqCst,
            );
            hook_closed.store(!hook_limits.open(), SeqCst);
            go_tx.send(()).expect("wake reader");
            let _ = done_rx.recv_timeout(Duration::from_millis(50));
        });

        assert_eq!(admitted.restated_of(&target, &clock, t189), (false, 0));
        reader.join().expect("reader finished");

        assert!(latch_still_closed.load(SeqCst));
        assert!(
            !reader_arrived.load(SeqCst),
            "concurrent 191 ms Room::arrives must not admit against raised free before 190 ms expiry is published"
        );
        assert!(
            saw_deadline.load(SeqCst),
            "190 ms deadline must be published before Since::restated raises free"
        );
        assert!(!limits.open());
        assert!(!arrives(&limits));
    }

    // Case 2: unbook_quiet reopens the latch right after Since::restated raises free.
    {
        let (admitted, limits, mask, clock, t0, target) = setup(true);
        mask.store(0, SeqCst);
        let t189 = t0 + Duration::from_millis(189);
        let t191 = t0 + Duration::from_millis(191);
        let (go_tx, go_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let reader_saw_open = Arc::new(AtomicBool::new(false));
        let unbook_reopened = Arc::new(AtomicBool::new(false));

        let reader_admitted = Arc::clone(&admitted);
        let reader_limits = Arc::clone(&limits);
        let reader_clock = Arc::clone(&clock);
        let reader_open = Arc::clone(&reader_saw_open);
        let reader = std::thread::spawn(move || {
            go_rx.recv().expect("start signal");
            let _ = reader_admitted.refresh(&reader_clock, t191);
            reader_open.store(reader_limits.open(), SeqCst);
            let _ = done_tx.send(());
        });

        let hook_limits = Arc::clone(&limits);
        let hook_reopened = Arc::clone(&unbook_reopened);
        super::after_restated(move || {
            assert!(hook_limits.unbook_quiet(FIRST));
            hook_reopened.store(hook_limits.open(), SeqCst);
            go_tx.send(()).expect("wake reader");
            let _ = done_rx.recv_timeout(Duration::from_millis(50));
        });

        assert_eq!(admitted.restated_of(&target, &clock, t189), (false, 0));
        reader.join().expect("reader finished");

        assert!(unbook_reopened.load(SeqCst));
        assert!(
            !reader_saw_open.load(SeqCst),
            "concurrent 191 ms refresh must not pass latch reopened by unbook_quiet before 190 ms expiry is published"
        );
        assert!(!limits.open());
    }

    // Case 3: panicking targeted restate restores valid_through to u64::MAX.
    {
        let (admitted, _limits, _mask, clock, t0, target) = setup(false);
        let t189 = t0 + Duration::from_millis(189);
        assert_eq!(admitted.restated_of(&target, &clock, t189), (false, 1));
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    }
}

#[test]
fn failed_replacement_raising_running_window_preserves_slow_rule_until_own_deadline() {
    let fast = SignalColumn::new("fast", "tokens", 0, Some(2_000));
    let slow = SignalColumn::new("slow", "tokens", 1, Some(60_000));
    let cols = [fast.clone(), slow.clone()];
    let mut admitted = Admitted::new(2);
    admitted.name_signals(&cols);

    let rule_fast = LoadLimitRule {
        signals: Box::from([(fast, 1.0)]),
        ..queued_and_sent(50.0)
    };
    let rule_slow = LoadLimitRule {
        signals: Box::from([(slow, 1.0)]),
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..queued_and_sent(50.0)
    };
    admitted.admit("fast_adm", (i32::MIN, -1), vec![rule_fast], COUNT_ONLY, [0]);
    admitted.admit("slow_adm", (i32::MIN, -1), vec![rule_slow], COUNT_ONLY, [1]);
    let fast_lim = admitted.load_limits(0, MODEL).expect("fast_adm");
    let slow_lim = admitted.load_limits(1, MODEL).expect("slow_adm");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_at = |window: i32, fast_v: f64, slow_v: f64, at: Instant| {
        let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        report.loads[0].values = vec![
            NamedValue {
                name: "fast".into(),
                unit: "tokens".into(),
                value: fast_v,
                age_ms: None,
            },
            NamedValue {
                name: "slow".into(),
                unit: "tokens".into(),
                value: slow_v,
                age_ms: None,
            },
        ];
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };
    let initial = snap_at(8, 10.0, 2.0, t0);
    admitted.staffed(
        &fast_lim,
        0,
        (&list, &ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    admitted.staffed(
        &slow_lim,
        0,
        (&list, &ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };
    assert_eq!(uses_of(&admitted), [(11.0, 50.0, 1), (3.0, 8.0, 1)]);

    let t1 = t0 + Duration::from_secs(1);
    let wider = snap_at(16, 4.0, 5.0, t1);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&wider, &clock, t1), 1);

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(3)),
        (false, 1)
    );
    assert!(!fast_lim.open());
    assert!(
        slow_lim.open(),
        "raising running window 8 -> 16 in a failed replacement must not close the 60s rule at 3s"
    );
    assert!(slow_lim.book(Part::default(), FIRST));
    slow_lim.unbook(FIRST);
    assert_eq!(uses_of(&admitted), [(0.0, 0.0, 0), (3.0, 8.0, 1)]);

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(30)),
        (false, 0)
    );
    assert!(slow_lim.open());

    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_secs(61)),
        (false, 1)
    );
    assert!(!slow_lim.open());
    assert!(!slow_lim.book(Part::default(), FIRST));
    assert_eq!(uses_of(&admitted), [(0.0, 0.0, 0), (0.0, 0.0, 0)]);
}

#[tokio::test]
async fn explicit_withdrawal_during_restate_panic_applies_registration_window_ceiling() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };

    for reg_label in [Some("2"), None] {
        let mask = Arc::new(AtomicU8::new(0));
        let mut builder =
            <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL)).dp_config(1, 2);
        if let Some(label) = reg_label {
            builder = builder.label("max_running_requests", label);
        }
        let worker = panicking_reads(Arc::new(builder.build()), Arc::clone(&mask));
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("registered");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            3600,
            false,
            false,
        ));

        let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
        initial_report.sampled_at = Some(t0);
        initial_report.loads[0].dp_rank = 1;
        initial_report.loads[0].max_running_requests = 8;
        initial_report.loads[0].values = vec![NamedValue {
            name: "sig".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        let p0 = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(worker.url().to_owned(), initial_report)],
            |_| Some(Arc::clone(&worker)),
        );

        let mut feed = monitor.subscribe();
        monitor.start_event_loop();
        let withdrawn = loop {
            let snap = feed.borrow_and_update().clone();
            if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
                break snap;
            }
            feed.changed().await.expect("withdrawal published");
        };

        let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(2);
        admitted.name_signals(std::slice::from_ref(&sig));
        let rule_window = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        let rule_signal = LoadLimitRule {
            signals: Box::from([(sig, 1.0)]),
            ..load_limit(&[], 5.0, None)
        };
        admitted.admit(
            "win_adm",
            (i32::MIN, -1),
            vec![rule_window],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "sig_adm",
            (i32::MIN, -1),
            vec![rule_signal],
            COUNT_ONLY,
            [1],
        );
        let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
        let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let _guard1 = Placed::from(Arc::clone(&worker)).guard(None);

        admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.reported(&p0, &clock, t0), 0);
        assert_eq!(uses_of(&admitted), [(1.0, 8.0, 1), (0.0, 5.0, 1)]);

        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(
            admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
            1
        );

        mask.store(0, SeqCst);
        assert_eq!(
            admitted.refresh(&clock, t0 + Duration::from_millis(101)),
            (false, 0)
        );
        assert!(
            win_lim.open(),
            "failed withdrawal with registration label {reg_label:?} and 1 live guard must keep booking open"
        );
        assert!(
            win_lim.book(Part::default(), FIRST),
            "1 live guard under registration label {reg_label:?} must remain bookable after 101 ms refresh"
        );
        win_lim.unbook(FIRST);
        assert_eq!(
            admitted
                .verdicts(&win_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(false)
        );

        if reg_label == Some("2") {
            assert_eq!(uses_of(&admitted), [(1.0, 2.0, 1), (0.0, 0.0, 0)]);
            let guard2 = Placed::from(Arc::clone(&worker)).guard(None);
            admitted.sent(ids[0], 1, Part::default());
            assert!(
                !win_lim.open(),
                "2/2 live guards must trip the tightened registration ceiling before sweep"
            );
            assert!(!win_lim.book(Part::default(), FIRST));
            drop(guard2);
            let target = Target {
                id: ids[0],
                dp_rank: 1,
                ..Target::default()
            };
            assert_eq!(
                admitted.restated_of(&target, &clock, t0 + Duration::from_millis(102)),
                (false, 0)
            );
            assert!(win_lim.open());
        } else {
            assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
            assert!(win_lim.open());
            let mut unbounded = false;
            admitted.uses(|u| {
                if u.admission == "win_adm" {
                    unbounded = u.without_window == 1;
                }
            });
            assert!(unbounded);
        }

        monitor.stop().await;
    }

    server.abort_all();
}

#[test]
fn failed_publication_tightening_running_window_without_signal_deadline_enforces_new_ceiling() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap = |window: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };

    // Case A: 8 -> 4 with no aged signal rules (valid_through == u64::MAX).
    {
        let mask = Arc::new(AtomicU8::new(0));
        let worker = panicking_worker(0, None, Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let mut admitted = Admitted::new(1);
        let rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        admitted.admit("win_adm", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let limits = admitted.load_limits(0, MODEL).expect("win_adm");
        let _guards: Vec<_> = (0..4)
            .map(|_| Placed::from(Arc::clone(&worker)).guard(None))
            .collect();
        let p0 = snap(8, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
        assert!(limits.open());
        assert_eq!(uses_of(&admitted), [(4.0, 8.0, 1)]);

        let t1 = t0 + Duration::from_secs(1);
        let p1 = snap(4, t1);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&p1, &clock, t1), 1);
        assert!(
            !limits.open(),
            "failed publication tightening 8 -> 4 with valid_through == u64::MAX must close 4/4 worker"
        );
        assert!(!limits.book(Part::default(), FIRST));
        assert_eq!(uses_of(&admitted), [(4.0, 4.0, 1)]);
    }

    // Case B: 8 -> None falling back to registration label 1 with valid_through == u64::MAX.
    {
        let mask = Arc::new(AtomicU8::new(0));
        let worker = panicking_worker(0, Some(1), Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let mut admitted = Admitted::new(1);
        let rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        admitted.admit("win_adm", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let limits = admitted.load_limits(0, MODEL).expect("win_adm");
        let _guard = Placed::from(Arc::clone(&worker)).guard(None);
        let p0 = snap(8, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
        assert!(limits.open());

        let t1 = t0 + Duration::from_secs(1);
        let p1 = snap(0, t1);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&p1, &clock, t1), 1);
        assert!(
            !limits.open(),
            "failed publication clearing report window to None must enforce tighter registration label 1"
        );
        assert!(!limits.book(Part::default(), FIRST));
        assert_eq!(uses_of(&admitted), [(1.0, 1.0, 1)]);
    }

    // Case C: None (unbounded) -> 4 with valid_through == u64::MAX.
    {
        let mask = Arc::new(AtomicU8::new(0));
        let worker = panicking_worker(0, None, Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let mut admitted = Admitted::new(1);
        let rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        admitted.admit("win_adm", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
        let limits = admitted.load_limits(0, MODEL).expect("win_adm");
        let _guards: Vec<_> = (0..4)
            .map(|_| Placed::from(Arc::clone(&worker)).guard(None))
            .collect();
        let p0 = snap(0, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
        assert!(limits.open());

        let t1 = t0 + Duration::from_secs(1);
        let p1 = snap(4, t1);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&p1, &clock, t1), 1);
        assert!(
            !limits.open(),
            "failed publication tightening unbounded window to 4 must close 4/4 worker"
        );
        assert!(!limits.book(Part::default(), FIRST));
        assert_eq!(uses_of(&admitted), [(4.0, 4.0, 1)]);
    }
}

#[tokio::test]
async fn not_ready_withdrawal_panic_in_metadata_or_readiness_still_invalidates_or_tightens_ceiling()
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };

    for (already_not_ready, panic_bit) in [(false, PANIC_METADATA), (true, PANIC_ROUTING_STATE)] {
        let mask = Arc::new(AtomicU8::new(0));
        let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
            .dp_config(1, 2)
            .label("max_running_requests", "1")
            .build();
        let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("registered");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            3600,
            false,
            false,
        ));

        let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
        initial_report.sampled_at = Some(t0);
        initial_report.loads[0].dp_rank = 1;
        initial_report.loads[0].max_running_requests = 8;
        initial_report.loads[0].values = vec![NamedValue {
            name: "sig".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        let p0 = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(worker.url().to_owned(), initial_report)],
            |_| Some(Arc::clone(&worker)),
        );

        let mut feed = monitor.subscribe();
        monitor.start_event_loop();
        let withdrawn = loop {
            let snap = feed.borrow_and_update().clone();
            if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
                break snap;
            }
            feed.changed().await.expect("withdrawal published");
        };

        let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(2);
        admitted.name_signals(std::slice::from_ref(&sig));
        let rule_window = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        let rule_signal = LoadLimitRule {
            signals: Box::from([(sig, 1.0)]),
            ..load_limit(&[], 5.0, None)
        };
        admitted.admit(
            "win_adm",
            (i32::MIN, -1),
            vec![rule_window],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "sig_adm",
            (i32::MIN, -1),
            vec![rule_signal],
            COUNT_ONLY,
            [1],
        );
        let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
        let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let guard = Placed::from(Arc::clone(&worker)).guard(None);

        admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.reported(&p0, &clock, t0), 0);
        assert!(win_lim.open());

        worker.set_status(WorkerStatus::NotReady);
        if already_not_ready {
            assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(50)).1, 0);
            assert_eq!(uses_of(&admitted), [(0.0, 0.0, 0), (0.0, 0.0, 0)]);
        }

        mask.store(panic_bit, SeqCst);
        assert_eq!(
            admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
            1
        );

        mask.store(0, SeqCst);
        worker.set_status(WorkerStatus::Ready);
        assert_eq!(
            admitted.refresh(&clock, t0 + Duration::from_millis(101)),
            (false, 0)
        );
        assert_eq!(
            admitted
                .verdicts(&win_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(true),
            "NotReady withdrawal panic ({panic_bit}) must not leave 1/1 worker with room at stale window 8"
        );
        assert!(!win_lim.open());
        assert!(!win_lim.book(Part::default(), FIRST));
        assert_eq!(uses_of(&admitted), [(0.0, 0.0, 0), (0.0, 0.0, 0)]);

        assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
        assert_eq!(uses_of(&admitted), [(1.0, 1.0, 1), (0.0, 0.0, 0)]);
        assert!(!win_lim.open());

        drop(guard);
        let target = Target {
            id: ids[0],
            dp_rank: 1,
            ..Target::default()
        };
        assert_eq!(
            admitted.restated_of(&target, &clock, t0 + Duration::from_millis(103)),
            (false, 0)
        );
        assert!(win_lim.open());
        assert!(win_lim.book(Part::default(), FIRST));
        win_lim.unbook(FIRST);

        monitor.stop().await;
    }

    server.abort_all();
}

#[test]
fn tightening_late_worker_load_panic_closes_admission_and_sized_room() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap = |window: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };

    for sized in [true, false] {
        let mask = Arc::new(AtomicU8::new(0));
        let base = if sized {
            ready_worker(&url_of(0), MODEL)
        } else {
            without_runtime_state(ready_worker(&url_of(0), MODEL))
        };
        let worker = panicking_reads(base, Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let mut admitted = Admitted::new(1);
        let rule = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            request_terms: if sized {
                RequestTerms {
                    prompt: 1.0,
                    output: 0.0,
                }
            } else {
                RequestTerms::default()
            },
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        let hold = if sized {
            sizing(Hold {
                enforce: true,
                ..COUNT_ONLY
            })
        } else {
            COUNT_ONLY
        };
        admitted.admit("win_adm", (i32::MIN, -1), vec![rule], hold, [0]);
        let limits = admitted.load_limits(0, MODEL).expect("win_adm");
        let _guard = Placed::from(Arc::clone(&worker)).guard(None);

        let p0 = snap(8, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert!(limits.open());

        let reads = Arc::new(AtomicUsize::new(0));
        let armed = Arc::new(AtomicBool::new(true));
        let hook_reads = Arc::clone(&reads);
        let hook_armed = Arc::clone(&armed);
        let _load_hook = on_worker_load(move |_| {
            if hook_armed.load(SeqCst) && hook_reads.fetch_add(1, SeqCst) >= 1 {
                panic_any("late Worker::load panic during tightening");
            }
        });

        let t1 = t0 + Duration::from_secs(1);
        let p1 = snap(4, t1);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&p1, &clock, t1), 1);

        assert!(
            reads.load(SeqCst) >= 2,
            "tightening (sized={sized}) must reach the late Worker::load() read"
        );
        assert!(
            !limits.open(),
            "late Worker::load() panic during tightening (sized={sized}) must close admission"
        );
        assert!(
            !limits.book(Part::default(), FIRST),
            "late Worker::load() panic during tightening (sized={sized}) must block booking"
        );
        assert_eq!(
            admitted
                .verdicts(&limits, Some(-100))
                .overloaded(Role::Single, (ids[0], 0)),
            Some(true),
            "late Worker::load() panic during tightening (sized={sized}) must mark worker overloaded"
        );

        armed.store(false, SeqCst);
        mask.store(0, SeqCst);
        assert_eq!(admitted.swept(&clock, t1 + Duration::from_secs(1)).1, 0);
        assert!(limits.open());
        assert_eq!(
            admitted
                .verdicts(&limits, Some(-100))
                .overloaded(Role::Single, (ids[0], 0)),
            Some(false)
        );
    }
}

#[test]
fn sweep_and_publication_recovery_publish_earlier_deadline_before_raising_free() {
    let snap = |window: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };

    for via_sweep in [true, false] {
        let held = SignalColumn::new("held", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&held));
        let rule = LoadLimitRule {
            signals: Box::from([(held, 1.0)]),
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..queued_and_sent(5.0)
        };
        admitted.admit(
            "batch",
            (i32::MIN, -1),
            vec![rule],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let admitted = Arc::new(admitted);
        let limits = admitted.load_limits(0, MODEL).expect("batch");
        let mask = Arc::new(AtomicU8::new(0));
        let w0 = panicking_reads(ready_worker(&url_of(0), MODEL), Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let ids = [worker_id(&*w0)];
        let clock = Arc::new(DecisionClock::new());
        let t0 = Instant::now();

        let p0 = snap(8, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert!(limits.open());
        assert!(limits.book(Part::default(), FIRST));

        let t90 = t0 + Duration::from_millis(90);
        let p1 = snap(4, t90);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&p1, &clock, t90), 1);
        assert!(!limits.open());
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);

        mask.store(0, SeqCst);
        let t189 = t0 + Duration::from_millis(189);
        let t191 = t0 + Duration::from_millis(191);
        let (go_tx, go_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let reader_saw_open = Arc::new(AtomicBool::new(false));
        let saw_deadline = Arc::new(AtomicBool::new(false));
        let unbook_reopened = Arc::new(AtomicBool::new(false));

        let reader_admitted = Arc::clone(&admitted);
        let reader_limits = Arc::clone(&limits);
        let reader_clock = Arc::clone(&clock);
        let reader_open = Arc::clone(&reader_saw_open);
        let reader = std::thread::spawn(move || {
            go_rx.recv().expect("start signal");
            let _ = reader_admitted.refresh(&reader_clock, t191);
            reader_open.store(reader_limits.open(), SeqCst);
            let _ = done_tx.send(());
        });

        let hook_admitted = Arc::clone(&admitted);
        let hook_limits = Arc::clone(&limits);
        let hook_clock = Arc::clone(&clock);
        let hook_deadline = Arc::clone(&saw_deadline);
        let hook_reopened = Arc::clone(&unbook_reopened);
        super::after_restated(move || {
            let through = hook_admitted.valid_through.load(Acquire);
            hook_deadline.store(
                through != u64::MAX && hook_clock.micros(t191) > through,
                SeqCst,
            );
            assert!(hook_limits.unbook_quiet(FIRST));
            hook_reopened.store(hook_limits.open(), SeqCst);
            go_tx.send(()).expect("wake reader");
            let _ = done_rx.recv_timeout(Duration::from_millis(50));
        });

        if via_sweep {
            assert_eq!(admitted.swept(&clock, t189).1, 0);
        } else {
            let p2 = snap(4, t90);
            assert_eq!(admitted.reported(&p2, &clock, t189), 0);
        }
        reader.join().expect("reader finished");

        assert!(unbook_reopened.load(SeqCst));
        assert!(
            saw_deadline.load(SeqCst),
            "190 ms deadline must be published before Since::restated raises free (via_sweep={via_sweep})"
        );
        assert!(
            !reader_saw_open.load(SeqCst),
            "concurrent 191 ms refresh must not admit expired capacity after unbook_quiet (via_sweep={via_sweep})"
        );
        assert!(!limits.open());
    }
}

#[tokio::test]
async fn explicit_withdrawal_during_restate_panic_widens_local_running_window_to_registration_or_unbounded(
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.used, u.ceiling, u.workers, u.without_window)));
        out
    };

    for (initial_window, reg_label) in [(1, Some("2")), (1, None), (2, None)] {
        let mask = Arc::new(AtomicU8::new(0));
        let mut builder =
            <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL)).dp_config(1, 2);
        if let Some(label) = reg_label {
            builder = builder.label("max_running_requests", label);
        }
        let worker = panicking_reads(Arc::new(builder.build()), Arc::clone(&mask));
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("registered");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            3600,
            false,
            false,
        ));

        let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
        initial_report.sampled_at = Some(t0);
        initial_report.loads[0].dp_rank = 1;
        initial_report.loads[0].max_running_requests = initial_window;
        initial_report.loads[0].values = vec![NamedValue {
            name: "sig".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        let p0 = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(worker.url().to_owned(), initial_report)],
            |_| Some(Arc::clone(&worker)),
        );

        let mut feed = monitor.subscribe();
        monitor.start_event_loop();
        let withdrawn = loop {
            let snap = feed.borrow_and_update().clone();
            if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
                break snap;
            }
            feed.changed().await.expect("withdrawal published");
        };

        let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(2);
        admitted.name_signals(std::slice::from_ref(&sig));
        let rule_window = LoadLimitRule {
            capacity: Some(OwnLimit::RunningWindow),
            rest: 100,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
        };
        let rule_signal = LoadLimitRule {
            signals: Box::from([(sig, 1.0)]),
            ..load_limit(&[], 5.0, None)
        };
        admitted.admit(
            "win_adm",
            (i32::MIN, -1),
            vec![rule_window],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "sig_adm",
            (i32::MIN, -1),
            vec![rule_signal],
            COUNT_ONLY,
            [1],
        );
        let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
        let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let ids = [worker_id(&*worker)];
        let _guard1 = Placed::from(Arc::clone(&worker)).guard(None);

        admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        assert_eq!(admitted.reported(&p0, &clock, t0), 0);
        assert_eq!(win_lim.open(), initial_window > 1);

        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(
            admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
            1
        );

        mask.store(0, SeqCst);
        assert_eq!(
            admitted.refresh(&clock, t0 + Duration::from_millis(101)),
            (false, 0)
        );
        assert!(
            win_lim.open(),
            "withdrawal from {initial_window} to {reg_label:?} must clear stale marks and keep 1 live guard open"
        );
        assert!(
            win_lim.book(Part::default(), FIRST),
            "withdrawal from {initial_window} to {reg_label:?} must allow booking at 1 live guard"
        );
        win_lim.unbook(FIRST);
        assert_eq!(
            admitted
                .verdicts(&win_lim, Some(-100))
                .overloaded(Role::Single, (ids[0], 1)),
            Some(false)
        );

        let guard2 = Placed::from(Arc::clone(&worker)).guard(None);
        admitted.sent(ids[0], 1, Part::default());
        if reg_label == Some("2") {
            assert_eq!(uses_of(&admitted), [(2.0, 2.0, 1, 0), (0.0, 0.0, 0, 0)]);
            assert!(
                !win_lim.open(),
                "2/2 live guards must trip widened registration label 2"
            );
            assert!(!win_lim.book(Part::default(), FIRST));
        } else {
            assert_eq!(uses_of(&admitted)[0].3, 1);
            assert!(
                win_lim.open(),
                "withdrawal from {initial_window} to None must leave ceiling unbounded before sweep"
            );
            assert!(win_lim.book(Part::default(), FIRST));
            win_lim.unbook(FIRST);
        }
        drop(guard2);

        monitor.stop().await;
    }

    server.abort_all();
}

#[tokio::test]
async fn withdrawal_widening_with_status_panic_preserves_not_ready_and_fault_accounting() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .label("max_running_requests", "2")
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 1;
    initial_report.loads[0].values = vec![NamedValue {
        name: "sig".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&sig));
    let rule_window = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let rule_signal = LoadLimitRule {
        signals: Box::from([(sig, 1.0)]),
        ..load_limit(&[], 5.0, None)
    };
    admitted.admit(
        "win_adm",
        (i32::MIN, -1),
        vec![rule_window],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "sig_adm",
        (i32::MIN, -1),
        vec![rule_signal],
        COUNT_ONLY,
        [1],
    );
    let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
    let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let _guard = Placed::from(Arc::clone(&worker)).guard(None);

    admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(!win_lim.open());

    worker.set_status(WorkerStatus::NotReady);
    mask.store(PANIC_STATUS, SeqCst);
    assert_eq!(
        admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1,
        "status() panic after observing healthy == false must retain fault accounting"
    );

    let member = admitted
        .member_of(&win_lim, 0, (ids[0], 1))
        .expect("win_adm member");
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "secondary status() panic must preserve NOT_READY on unhealthy worker"
    );
    assert!(
        !win_lim.open(),
        "withdrawal widening must not reopen admission for an unhealthy worker"
    );
    assert!(
        !win_lim.book(Part::default(), FIRST),
        "unhealthy worker must remain unbookable after withdrawal widening"
    );

    mask.store(0, SeqCst);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_millis(101)),
        (false, 0)
    );
    assert!(!win_lim.open());
    assert!(!win_lim.book(Part::default(), FIRST));

    worker.set_status(WorkerStatus::Ready);
    assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
    assert!(win_lim.open());
    assert!(win_lim.book(Part::default(), FIRST));
    win_lim.unbook(FIRST);

    monitor.stop().await;
    server.abort_all();
}

#[tokio::test]
async fn sweep_recovery_load_panic_on_trailing_unbounded_rule_closes_finite_rule_after_withdrawal_widening(
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 1;
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let mut admitted = Admitted::new(1);
    let rule_fixed = load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None);
    let rule_window = LoadLimitRule {
        index: 1,
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    admitted.admit(
        "pair_rules",
        (i32::MIN, -1),
        vec![rule_fixed, rule_window],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("pair_rules");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let _guard = Placed::from(Arc::clone(&worker)).guard(None);

    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(!limits.open());

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1
    );
    assert!(
        limits.open(),
        "early withdrawal widening must clear window 1 mark"
    );

    mask.store(0, SeqCst);
    let reads = Arc::new(AtomicUsize::new(0));
    let armed = Arc::new(AtomicBool::new(true));
    let hook_reads = Arc::clone(&reads);
    let hook_armed = Arc::clone(&armed);
    let _load_hook = on_worker_load(move |_| {
        if hook_armed.load(SeqCst) && hook_reads.fetch_add(1, SeqCst) >= 1 {
            panic_any("trailing infinite rule load panic during recovery sweep");
        }
    });

    assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
    assert!(
        reads.load(SeqCst) >= 2,
        "sweep must read fixed rule then panic on trailing unbounded rule"
    );
    assert!(
        !limits.open(),
        "load panic on trailing unbounded rule during swept() must close finite rule"
    );
    assert!(
        !limits.book(Part::default(), FIRST),
        "admission must not remain bookable after load panic during swept()"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(true)
    );

    armed.store(false, SeqCst);
    assert_eq!(admitted.swept(&clock, t0 + Duration::from_secs(2)).1, 0);
    assert!(limits.open());
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );

    monitor.stop().await;
    server.abort_all();
}

#[tokio::test]
async fn metadata_panic_preserves_pending_local_rebind_for_subsequent_withdrawal_restoration() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .label("max_running_requests", "2")
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 8;
    initial_report.loads[0].values = vec![NamedValue {
        name: "sig".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );
    let mut no_win_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    no_win_report.sampled_at = Some(t0 + Duration::from_millis(50));
    no_win_report.loads[0].dp_rank = 1;
    no_win_report.loads[0].max_running_requests = 0;
    no_win_report.loads[0].values = vec![NamedValue {
        name: "sig".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let p_reg = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), no_win_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let sig = SignalColumn::new("sig", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&sig));
    let rule_window = || LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let rule_signal = LoadLimitRule {
        signals: Box::from([(sig, 1.0)]),
        ..load_limit(&[], 5.0, None)
    };
    admitted.admit(
        "win_adm",
        (i32::MIN, -1),
        vec![rule_window()],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "sig_adm",
        (i32::MIN, -1),
        vec![rule_signal],
        COUNT_ONLY,
        [1],
    );
    let win_lim = admitted.load_limits(0, MODEL).expect("win_adm");
    let sig_lim = admitted.load_limits(1, MODEL).expect("sig_adm");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let _guard1 = Placed::from(Arc::clone(&worker)).guard(None);
    let uses_of = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push((u.admission.to_owned(), u.used, u.ceiling, u.workers)));
        out
    };

    admitted.staffed(&win_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    admitted.staffed(&sig_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(win_lim.open());

    mask.store(PANIC_METADATA, SeqCst);
    assert_eq!(
        admitted.reported(&p_reg, &clock, t0 + Duration::from_millis(50)),
        1
    );
    assert!(!win_lim.open());
    assert!(!win_lim.book(Part::default(), FIRST));

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1
    );

    mask.store(0, SeqCst);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_millis(101)),
        (false, 0)
    );
    assert!(
        win_lim.open(),
        "subsequent withdrawal with readable metadata must restore local registration ceiling 2"
    );
    assert!(
        win_lim.book(Part::default(), FIRST),
        "1/2 live guards must be bookable after metadata recovers across withdrawal"
    );
    win_lim.unbook(FIRST);
    assert_eq!(
        admitted
            .verdicts(&win_lim, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );
    assert_eq!(
        uses_of(&admitted),
        [
            ("win_adm".to_owned(), 1.0, 2.0, 1),
            ("sig_adm".to_owned(), 0.0, 0.0, 0),
        ]
    );

    let guard2 = Placed::from(Arc::clone(&worker)).guard(None);
    admitted.sent(ids[0], 1, Part::default());
    assert!(
        !win_lim.open(),
        "2/2 live guards must trip restored ceiling 2"
    );
    assert!(!win_lim.book(Part::default(), FIRST));
    drop(guard2);

    let mut never_admitted = Admitted::new(1);
    never_admitted.admit(
        "never_applied_adm",
        (i32::MIN, -1),
        vec![rule_window()],
        COUNT_ONLY,
        [0],
    );
    let never_lim = never_admitted
        .load_limits(0, MODEL)
        .expect("never_applied_adm");
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    never_admitted.staffed(&never_lim, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert!(!never_lim.open());
    assert_eq!(
        never_admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
        1
    );
    assert!(
        !never_lim.open(),
        "never-applied local rule must remain uncounted across withdrawal with readable metadata"
    );
    assert_eq!(
        uses_of(&never_admitted),
        [("never_applied_adm".to_owned(), 0.0, 0.0, 0)]
    );

    monitor.stop().await;
    server.abort_all();
}

#[tokio::test]
async fn unsent_pick_paused_across_withdrawal_widening_does_not_restore_stale_overload_mark() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 1;
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    admitted.admit("sent_win", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("sent_win");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);
    assert!(limits.open());

    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_faults = Arc::new(AtomicUsize::new(0));
    let h_ran = Arc::clone(&hook_ran);
    let h_faults = Arc::clone(&hook_faults);
    let h_mask = Arc::clone(&mask);
    let h_admitted = Arc::clone(&admitted);
    let h_clock = Arc::clone(&clock);
    let h_withdrawn = Arc::clone(&withdrawn);
    super::at_the_crossing(move || {
        h_ran.store(true, SeqCst);
        h_mask.store(PANIC_ROUTING_STATE, SeqCst);
        let faults = h_admitted.reported(&h_withdrawn, &h_clock, t0 + Duration::from_millis(90));
        h_faults.store(faults as usize, SeqCst);
    });

    let target = Target {
        id: ids[0],
        dp_rank: 1,
        ..Target::default()
    };
    assert!(admitted.record(
        BookingKey::Seed(1),
        &limits,
        Part::default(),
        FIRST,
        &target
    ));

    assert!(hook_ran.load(SeqCst), "unsent pick must pause at crossed()");
    assert_eq!(hook_faults.load(SeqCst), 1);
    assert!(
        limits.open(),
        "unsent pick resuming after withdrawal widening must not leave stale overload mark"
    );
    assert!(
        limits.book(Part::default(), FIRST),
        "widened unbounded sent.requests rule must stay bookable after unsent pick resumes"
    );
    limits.unbook(FIRST);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 1)),
        Some(false)
    );

    mask.store(0, SeqCst);
    monitor.stop().await;
    server.abort_all();
}

#[tokio::test]
async fn withdrawal_fallback_to_unbounded_warns_once_and_does_not_duplicate_on_sweep() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    initial_report.loads[0].max_running_requests = 1;
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let mut admitted = Admitted::new(1);
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    admitted.admit("win_adm", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("win_adm");

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let _guard = Placed::from(Arc::clone(&worker)).guard(None);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert_eq!(admitted.reported(&p0, &clock, t0), 0);

    let of_window = |line: &&str| line.contains("states no running window");
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let fallback_log = edges::tests::logged(|| {
        assert_eq!(
            admitted.reported(&withdrawn, &clock, t0 + Duration::from_millis(90)),
            1
        );
    });
    assert_eq!(
        fallback_log.lines().filter(of_window).count(),
        1,
        "withdrawal fallback to unbounded must emit once-per-worker warning: {fallback_log}"
    );

    mask.store(0, SeqCst);
    let sweep_log = edges::tests::logged(|| {
        assert_eq!(admitted.swept(&clock, t0 + Duration::from_millis(102)).1, 0);
    });
    assert_eq!(
        sweep_log.lines().filter(of_window).count(),
        0,
        "recovery sweep must not duplicate warning already emitted on fallback: {sweep_log}"
    );

    monitor.stop().await;
    server.abort_all();
}

#[tokio::test]
async fn retry_retention_prefers_newer_withdrawal_over_older_idle_sample_and_survives_refresh() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask = Arc::new(AtomicU8::new(0));
    let built = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL))
        .dp_config(1, 2)
        .build();
    let worker = panicking_reads(Arc::new(built), Arc::clone(&mask));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let worker_url = worker.url().to_owned();
    let other1 = ready_worker("http://retry-withdraw-other-1:8000", MODEL);
    let other2 = ready_worker("http://retry-withdraw-other-2:8000", MODEL);
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut initial_report = one_rank_load_reqs_only(10, 0.0, 0.0);
    initial_report.sampled_at = Some(t0);
    initial_report.loads[0].dp_rank = 1;
    let p0 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker_url.clone(), initial_report)],
        |_| Some(Arc::clone(&worker)),
    );
    let mut idle_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    idle_report.sampled_at = Some(t0 + Duration::from_secs(10));
    idle_report.loads[0].dp_rank = 1;
    let mut b_report = one_rank_load_reqs_only(0, 0.0, 0.0);
    b_report.sampled_at = Some(t0 + Duration::from_secs(1));
    b_report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 10.0,
        age_ms: None,
    }];
    let idle_older = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (worker_url.clone(), idle_report),
            (other1.url().to_owned(), b_report),
        ],
        |u| (u == worker_url).then(|| Arc::clone(&worker)),
    );

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&worker).is_none() && snap.update_for(&worker).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let rule_b = expiring_queued_and_sent(&mut admitted, 5.0);
    admitted.admit("b", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [0]);
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_b = admitted.load_limits(1, MODEL).expect("b");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids_a = [worker_id(&*worker)];
    admitted.staffed(&limits_a, 0, (&list_a, &ids_a, None), Some(&p0), &clock, t0);
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(uses, [(10.0, 1)]);

    let list_b1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other1)]);
    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other1), Arc::clone(&other2)]);
    let ids_b1 = [worker_id(&*other1)];
    let ids_b2 = [worker_id(&*other1), worker_id(&*other2)];

    mask.store(PANIC_URL, SeqCst);
    admitted.staffed(
        &limits_b,
        0,
        (&list_b1, &ids_b1, None),
        Some(&idle_older),
        &clock,
        t0 + Duration::from_secs(1),
    );
    admitted.staffed(
        &limits_b,
        0,
        (&list_b2, &ids_b2, None),
        Some(&withdrawn),
        &clock,
        t0 + Duration::from_secs(2),
    );

    let mut uses_b = Vec::new();
    admitted.uses(|u| {
        if u.admission == "b" {
            uses_b.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses_b,
        [(10.0, 1)],
        "B must hold an active expiring signal before Update::Refresh"
    );

    // Update::Refresh must not clear or consume an unread retry snapshot before a sweep reads it.
    mask.store(0, SeqCst);
    let after_expiry = t0 + Duration::from_secs(2) + MAX_AGE;
    let (_, refresh_faults) = admitted.refresh(&clock, after_expiry);
    assert_eq!(refresh_faults, 0);
    uses_b.clear();
    admitted.uses(|u| {
        if u.admission == "b" {
            uses_b.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses_b,
        [(0.0, 0)],
        "admitted.refresh must exercise Update::Refresh and uncount B's expired signal"
    );
    uses.clear();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses,
        [(10.0, 1)],
        "Update::Refresh must leave A's unread withdrawal snapshot untouched before sweeping"
    );

    let (deferred, faults) = admitted.swept(&clock, after_expiry + Duration::from_secs(1));
    drop(deferred);
    assert_eq!(faults, 0);

    uses.clear();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses,
        [(0.0, 0)],
        "newer withdrawal publication must replace older idle sample in retry and clear report on sweep"
    );
    monitor.stop().await;
    server.abort_all();
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retain_retry_replaces_same_publication_snapshot_to_release_obsolete_fleet_snapshot() {
    let mask_a = Arc::new(AtomicU8::new(0));
    let mask_b = Arc::new(AtomicU8::new(0));
    let wa = panicking_worker(0, None, Arc::clone(&mask_a));
    let wb = panicking_worker(1, None, Arc::clone(&mask_b));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&wa)).expect("wa");
    registry.register(Arc::clone(&wb)).expect("wb");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "c",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_c = admitted.load_limits(1, MODEL).expect("c");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa), Arc::clone(&wb)]);
    let ids_a = [worker_id(&*wa), worker_id(&*wb)];
    admitted.staffed(&limits_a, 0, (&list_a, &ids_a, None), Some(&s0), &clock, t0);

    monitor.apply_pushed_load(&wa, 0, &QueuedSample(0), t0 + Duration::from_secs(1));
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let s1_weak = Arc::downgrade(&s1);

    let other1 = ready_worker("http://same-pub-other-1:8000", MODEL);
    let other2 = ready_worker("http://same-pub-other-2:8000", MODEL);
    let other3 = ready_worker("http://same-pub-other-3:8000", MODEL);
    let list_c1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other1)]);
    let list_c2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other2)]);
    let list_c3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other3)]);
    let ids_c1 = [worker_id(&*other1)];
    let ids_c2 = [worker_id(&*other2)];
    let ids_c3 = [worker_id(&*other3)];

    let join_c =
        |list: &Arc<[Arc<dyn Worker>]>, ids: &[WorkerId], snap: &Arc<LoadSnapshot>, at: Instant| {
            let mut deferred = DeferredDrops::default();
            admitted.staffed_into_pools(
                &limits_c,
                &[Some((0, (list, None, ids, None, 0)))],
                Some(snap),
                (&clock, at),
                &mut deferred,
                (|_| true, |_| {}),
            );
        };

    mask_a.store(PANIC_URL, SeqCst);
    join_c(&list_c1, &ids_c1, &s1, t0 + Duration::from_secs(1));
    drop(s1);

    monitor.apply_pushed_load(&wb, 0, &QueuedSample(7), t0 + Duration::from_secs(2));
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    assert_eq!(
        s1_weak.strong_count(),
        1,
        "S1 must stay retained for A until S2 arrives"
    );
    assert_eq!(
        s2.publication_at(&url_of(0), wa.as_ref()),
        s1_weak
            .upgrade()
            .and_then(|s| s.publication_at(&url_of(0), wa.as_ref())),
        "S2 must carry A's exact same unread publication number"
    );

    mask_b.store(PANIC_URL, SeqCst);
    join_c(&list_c2, &ids_c2, &s2, t0 + Duration::from_secs(2));
    drop(s2);
    assert_eq!(
        s1_weak.strong_count(),
        0,
        "newer fleet snapshot with the same unread publication must replace S1 so S1 is not pinned"
    );

    mask_a.store(0, SeqCst);
    mask_b.store(0, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(3));
    drop(deferred);
    assert_eq!(faults, 0);
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(uses, [(7.0, 2)]);

    monitor.apply_pushed_load(&wb, 0, &QueuedSample(2), t0 + Duration::from_secs(4));
    monitor.flush_pushed_for_test();
    let s3 = monitor.load_snapshot();
    let s3_weak = Arc::downgrade(&s3);
    mask_a.store(PANIC_URL, SeqCst);
    join_c(&list_c3, &ids_c3, &s3, t0 + Duration::from_secs(4));
    drop(s3);
    drop(monitor);
    assert_eq!(
        s3_weak.strong_count(),
        0,
        "already-read publication for A must not retain S3 on a later url() panic"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retain_retry_keeps_newer_same_stream_snapshot_on_reverse_order_joins() {
    let mask_a = Arc::new(AtomicU8::new(0));
    let mask_b = Arc::new(AtomicU8::new(0));
    let wa = panicking_worker(0, None, Arc::clone(&mask_a));
    let wb = panicking_worker(1, None, Arc::clone(&mask_b));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&wa)).expect("wa");
    registry.register(Arc::clone(&wb)).expect("wb");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "c",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_c = admitted.load_limits(1, MODEL).expect("c");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa), Arc::clone(&wb)]);
    let ids_a = [worker_id(&*wa), worker_id(&*wb)];
    admitted.staffed(&limits_a, 0, (&list_a, &ids_a, None), Some(&s0), &clock, t0);

    monitor.apply_pushed_load(&wa, 0, &QueuedSample(0), t0 + Duration::from_secs(1));
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let s1_weak = Arc::downgrade(&s1);

    monitor.apply_pushed_load(&wb, 0, &QueuedSample(7), t0 + Duration::from_secs(2));
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    let s2_weak = Arc::downgrade(&s2);
    drop(monitor);
    assert_eq!(
        s2.publication_at(&url_of(0), wa.as_ref()),
        s1.publication_at(&url_of(0), wa.as_ref()),
        "S2 must carry A's exact same unread publication number as S1"
    );

    let other1 = ready_worker("http://rev-pub-other-1:8000", MODEL);
    let other2 = ready_worker("http://rev-pub-other-2:8000", MODEL);
    let list_c1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other1)]);
    let list_c2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other2)]);
    let ids_c1 = [worker_id(&*other1)];
    let ids_c2 = [worker_id(&*other2)];

    let join_c =
        |list: &Arc<[Arc<dyn Worker>]>, ids: &[WorkerId], snap: &Arc<LoadSnapshot>, at: Instant| {
            let mut deferred = DeferredDrops::default();
            admitted.staffed_into_pools(
                &limits_c,
                &[Some((0, (list, None, ids, None, 0)))],
                Some(snap),
                (&clock, at),
                &mut deferred,
                (|_| true, |_| {}),
            );
        };

    mask_a.store(PANIC_URL, SeqCst);
    mask_b.store(PANIC_URL, SeqCst);
    join_c(&list_c1, &ids_c1, &s2, t0 + Duration::from_secs(2));
    drop(s2);
    assert_eq!(
        s2_weak.strong_count(),
        2,
        "S2 must be retained for both A and B after failing url() reads"
    );

    join_c(&list_c2, &ids_c2, &s1, t0 + Duration::from_secs(2));
    drop(s1);
    assert!(
        s1_weak.upgrade().is_none(),
        "delayed earlier same-stream snapshot S1 must not replace S2 or stay pinned (strong_count={})",
        s1_weak.strong_count()
    );
    assert_eq!(
        s2_weak.strong_count(),
        2,
        "S2 must remain retained for both A and B after delayed S1 join"
    );

    mask_a.store(0, SeqCst);
    mask_b.store(0, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(3));
    drop(deferred);
    assert_eq!(faults, 0);
    assert_eq!(
        s2_weak.strong_count(),
        0,
        "sweep must release S2 once both workers recover"
    );
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(uses, [(7.0, 2)]);
}

fn with_tracing_panic_hook(needle: &'static str, f: impl FnOnce()) -> (bool, bool) {
    use tracing::{
        subscriber::{self, NoSubscriber},
        Dispatch,
    };

    struct TracingHookPanic;

    struct PanicOnLog {
        armed: Arc<AtomicBool>,
        needle: &'static str,
        buf: String,
    }

    impl io::Write for PanicOnLog {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed.load(SeqCst) {
                self.buf.push_str(&String::from_utf8_lossy(bytes));
                if self.buf.contains(self.needle) {
                    self.armed.store(false, SeqCst);
                    panic_any(TracingHookPanic);
                }
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let armed = Arc::new(AtomicBool::new(true));
    let writer_flag = Arc::clone(&armed);
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(move || PanicOnLog {
            armed: Arc::clone(&writer_flag),
            needle,
            buf: String::new(),
        })
        .finish();
    let _beside = Dispatch::new(NoSubscriber::default());
    let unwound = match catch_unwind(AssertUnwindSafe(|| subscriber::with_default(subscriber, f))) {
        Ok(()) => false,
        Err(err) if err.is::<TracingHookPanic>() && !armed.load(SeqCst) => true,
        Err(err) => resume_unwind(err),
    };
    (unwound, !armed.load(SeqCst))
}

fn with_no_window_panic_hook(f: impl FnOnce()) -> (bool, bool) {
    with_tracing_panic_hook("states no running window", f)
}

fn with_panic_on_no_window(f: impl FnOnce()) -> bool {
    with_no_window_panic_hook(f).0
}

struct WindowSignalSample {
    window: i32,
    values: Vec<(&'static str, f64)>,
}

impl LoadRecord for WindowSignalSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            max_running_requests: self.window,
            values: self
                .values
                .iter()
                .map(|&(name, value)| NamedValue {
                    name: name.into(),
                    unit: "tokens".into(),
                    value,
                    age_ms: None,
                })
                .collect(),
            ..Default::default()
        }
    }
    fn values_sent(&self) -> usize {
        self.values.len()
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

fn two_max_running_rules(sig: SignalColumn) -> Vec<LoadLimitRule> {
    let sends_only = LoadLimitRule {
        index: 0,
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let sends_and_signal = LoadLimitRule {
        index: 1,
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        signals: Box::from([(sig, 1.0)]),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    vec![sends_only, sends_and_signal]
}

#[test]
fn join_warn_of_no_window_unwind_preserves_newly_armed_expiry_and_syncs_index() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let sig = SignalColumn::new("held", "tokens", 0, Some(100));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&sig));
    admitted.admit(
        "win_adm",
        (i32::MIN, -1),
        two_max_running_rules(sig),
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("win_adm");

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_worker(0, None, Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = [worker_id(&*w0)];
    let key = (ids[0], 0);

    let snap = |window: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(url_of(0), report)])
    };

    let p0 = snap(8, t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
    assert!(limits.open());
    assert_eq!(
        admitted.valid_through.load(Acquire),
        clock.micros(t0) + 100_000
    );

    let t90 = t0 + Duration::from_millis(90);
    let p90 = snap(4, t90);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&p90, &clock, t90), 1);
    assert!(!limits.open());
    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    {
        let kept = admitted.kept.lock();
        assert_eq!(kept.workers[&key].valid_through, u64::MAX);
        assert!(kept.expiries.is_empty());
    }

    let t95 = t0 + Duration::from_millis(95);
    let t95_end = clock.micros(t95) + 100_000;
    let p95 = snap(0, t95);
    mask.store(0, SeqCst);
    let unwound = with_panic_on_no_window(|| {
        let mut drops = DeferredDrops::default();
        let _ = admitted.staffed_into(
            &limits,
            0,
            (&list, &ids, None),
            Some(&p95),
            (&clock, t95),
            &mut drops,
        );
    });
    assert!(unwound, "warn_of_no_window panic must unwind staffed_into");
    assert!(
        limits.open(),
        "95 ms sample was counted before warn_unbound unwound"
    );
    assert_eq!(
        admitted.valid_through.load(Acquire),
        t95_end,
        "caught join unwind must keep newly armed 195 ms deadline instead of overwriting with MAX"
    );
    {
        let kept = admitted.kept.lock();
        assert_eq!(kept.workers[&key].valid_through, t95_end);
        assert!(
            kept.expiries.contains(&(t95_end, key)),
            "caught join unwind must synchronize expiry index with newly armed deadline"
        );
    }

    let t196 = t0 + Duration::from_millis(196);
    assert_eq!(admitted.refresh(&clock, t196).1, 0);
    assert!(
        !limits.open(),
        "refresh at 196 ms must expire the 95 ms sample after caught join unwind"
    );
    assert!(
        !limits.book(Part::default(), FIRST),
        "expired 95 ms capacity must not stay bookable at 196 ms"
    );
    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    assert_eq!(admitted.kept.lock().workers[&key].valid_through, u64::MAX);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn twin_unwind_paths_preserve_newly_armed_expiry_and_sync_expiries() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap = |place: usize, window: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].max_running_requests = window;
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(url_of(place), report)])
    };

    // Case 1: full Update::Publication unwind.
    {
        let sig = SignalColumn::new("held", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&sig));
        admitted.admit(
            "pub_full",
            (i32::MIN, -1),
            two_max_running_rules(sig),
            COUNT_ONLY,
            [0],
        );
        let limits = admitted.load_limits(0, MODEL).expect("pub_full");
        let mask = Arc::new(AtomicU8::new(0));
        let w0 = panicking_worker(0, None, Arc::clone(&mask));
        w0.set_status(WorkerStatus::NotReady);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let ids = [worker_id(&*w0)];
        let key = (ids[0], 0);
        admitted.staffed(&limits, 0, (&list, &ids, None), None, &clock, t0);
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);

        let t95 = t0 + Duration::from_millis(95);
        let t95_end = clock.micros(t95) + 100_000;
        w0.set_status(WorkerStatus::Ready);
        let p95 = snap(0, 0, t95);
        let unwound = with_panic_on_no_window(|| {
            let _ = admitted.reported(&p95, &clock, t95);
        });
        assert!(unwound, "full publication must unwind on warn_of_no_window");
        assert!(limits.open());
        assert_eq!(admitted.valid_through.load(Acquire), t95_end);
        {
            let kept = admitted.kept.lock();
            assert_eq!(kept.workers[&key].valid_through, t95_end);
            assert!(kept.expiries.contains(&(t95_end, key)));
        }

        let t196 = t0 + Duration::from_millis(196);
        assert_eq!(admitted.refresh(&clock, t196).1, 0);
        assert!(!limits.open());
        assert!(!limits.book(Part::default(), FIRST));
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    }

    // Case 2: incremental Update::Publication unwind.
    {
        let sig = SignalColumn::new("held", "tokens", 0, Some(100));
        let mask0 = Arc::new(AtomicU8::new(0));
        let mask1 = Arc::new(AtomicU8::new(0));
        let w0 = panicking_worker(0, None, Arc::clone(&mask0));
        let w1 = panicking_worker(1, None, Arc::clone(&mask1));
        w0.set_status(WorkerStatus::NotReady);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w0)).expect("w0");
        registry.register(Arc::clone(&w1)).expect("w1");
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let mut admitted = Admitted::new(2);
        admitted.name_signals(std::slice::from_ref(&sig));
        admitted.admit(
            "pub_inc",
            (i32::MIN, -1),
            two_max_running_rules(sig),
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "sibling",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let limits0 = admitted.load_limits(0, MODEL).expect("pub_inc");
        let limits1 = admitted.load_limits(1, MODEL).expect("sibling");
        let l0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
        let id0 = [worker_id(&*w0)];
        let id1 = [worker_id(&*w1)];
        let k0 = (id0[0], 0);
        monitor.apply_pushed_load(
            &w1,
            0,
            &WindowSignalSample {
                window: 0,
                values: Vec::new(),
            },
            t0,
        );
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();
        admitted.staffed(&limits0, 0, (&l0, &id0, None), None, &clock, t0);
        admitted.staffed(&limits1, 0, (&l1, &id1, None), Some(&s0), &clock, t0);
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);

        let t95 = t0 + Duration::from_millis(95);
        w0.set_status(WorkerStatus::Ready);
        monitor.apply_pushed_load(
            &w0,
            0,
            &WindowSignalSample {
                window: 0,
                values: vec![("held", 0.0)],
            },
            t95,
        );
        monitor.flush_pushed_for_test();
        let s95 = monitor.load_snapshot();
        let (_, s95_at) = s95.report_for(&w0).expect("s95 report");
        let t95_end = clock.micros(s95_at) + 100_000;
        let unwound = with_panic_on_no_window(|| {
            let _ = admitted.reported(&s95, &clock, t95);
        });
        assert!(
            unwound,
            "incremental publication must unwind on warn_of_no_window"
        );
        assert!(limits0.open());
        assert_eq!(admitted.valid_through.load(Acquire), t95_end);
        {
            let kept = admitted.kept.lock();
            assert_eq!(kept.workers[&k0].valid_through, t95_end);
            assert!(kept.expiries.contains(&(t95_end, k0)));
        }

        let t196 = t0 + Duration::from_millis(196);
        assert_eq!(admitted.refresh(&clock, t196).1, 0);
        assert!(!limits0.open());
        assert!(!limits0.book(Part::default(), FIRST));
    }

    // Cases 3 & 4: Update::Sweep and restated_of_with unwinds.
    for use_sweep in [true, false] {
        let sig = SignalColumn::new("held", "tokens", 0, Some(100));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&sig));
        admitted.admit(
            "parked_path",
            (i32::MIN, -1),
            two_max_running_rules(sig),
            COUNT_ONLY,
            [0],
        );
        let limits = admitted.load_limits(0, MODEL).expect("parked_path");
        let mask = Arc::new(AtomicU8::new(0));
        let w0 = panicking_worker(0, None, Arc::clone(&mask));
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let ids = [worker_id(&*w0)];
        let key = (ids[0], 0);

        let p0 = snap(0, 8, t0);
        admitted.staffed(&limits, 0, (&list, &ids, None), Some(&p0), &clock, t0);
        let t85 = t0 + Duration::from_millis(85);
        w0.set_status(WorkerStatus::NotReady);
        let (drops, faults) = admitted.swept(&clock, t85);
        drop(drops);
        assert_eq!(faults, 0);

        let t90 = t0 + Duration::from_millis(90);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
        assert_eq!(admitted.reported(&snap(0, 4, t90), &clock, t90), 1);
        let t95 = t0 + Duration::from_millis(95);
        let t95_end = clock.micros(t95) + 100_000;
        assert_eq!(admitted.reported(&snap(0, 0, t95), &clock, t95), 1);
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
        {
            let kept = admitted.kept.lock();
            assert_eq!(kept.workers[&key].valid_through, u64::MAX);
            assert!(kept.expiries.is_empty());
        }

        let t96 = t0 + Duration::from_millis(96);
        mask.store(0, SeqCst);
        w0.set_status(WorkerStatus::Ready);
        let unwound = with_panic_on_no_window(|| {
            if use_sweep {
                let (drops, _) = admitted.swept(&clock, t96);
                drop(drops);
            } else {
                let target = Target {
                    id: ids[0],
                    dp_rank: 0,
                    ..Target::default()
                };
                let _ = admitted.restated_of(&target, &clock, t96);
            }
        });
        assert!(
            unwound,
            "use_sweep={use_sweep}: must unwind on warn_of_no_window"
        );
        assert!(
            limits.open(),
            "use_sweep={use_sweep}: latch must reflect counted sample"
        );
        assert_eq!(admitted.valid_through.load(Acquire), t95_end);
        {
            let kept = admitted.kept.lock();
            assert_eq!(kept.workers[&key].valid_through, t95_end);
            assert!(kept.expiries.contains(&(t95_end, key)));
        }

        let t196 = t0 + Duration::from_millis(196);
        assert_eq!(admitted.refresh(&clock, t196).1, 0);
        assert!(
            !limits.open(),
            "use_sweep={use_sweep}: refresh at 196 ms must expire 95 ms sample"
        );
        assert!(!limits.book(Part::default(), FIRST));
    }

    // Case 5: restate_expired unwind preserves remaining expiry in expiries.
    {
        let fast = SignalColumn::new("fast", "tokens", 0, Some(50));
        let slow = SignalColumn::new("slow", "tokens", 1, Some(200));
        let mask0 = Arc::new(AtomicU8::new(0));
        let mask1 = Arc::new(AtomicU8::new(0));
        let w0 = panicking_worker(0, None, Arc::clone(&mask0));
        let w1 = panicking_worker(1, None, Arc::clone(&mask1));
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w0)).expect("w0");
        registry.register(Arc::clone(&w1)).expect("w1");
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let mut admitted = Admitted::new(3);
        admitted.name_signals(&[fast.clone(), slow.clone()]);
        let fast_rule = LoadLimitRule {
            signals: Box::from([(fast, 1.0)]),
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, None)
        };
        admitted.admit("fast_adm", (i32::MIN, -1), vec![fast_rule], COUNT_ONLY, [0]);
        admitted.admit(
            "slow_adm",
            (i32::MIN, -1),
            two_max_running_rules(slow),
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "other_adm",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let limits_fast = admitted.load_limits(0, MODEL).expect("fast_adm");
        let limits_slow = admitted.load_limits(1, MODEL).expect("slow_adm");
        let limits_other = admitted.load_limits(2, MODEL).expect("other_adm");
        let l0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
        let id0 = [worker_id(&*w0)];
        let id1 = [worker_id(&*w1)];
        let k0 = (id0[0], 0);

        monitor.apply_pushed_load(
            &w0,
            0,
            &WindowSignalSample {
                window: 0,
                values: vec![("fast", 0.0), ("slow", 0.0)],
            },
            t0,
        );
        monitor.apply_pushed_load(&w1, 0, &QueuedSample(0), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();
        w0.set_status(WorkerStatus::NotReady);
        admitted.staffed(&limits_fast, 0, (&l0, &id0, None), Some(&s0), &clock, t0);
        admitted.staffed(&limits_slow, 0, (&l0, &id0, None), Some(&s0), &clock, t0);
        admitted.staffed(&limits_other, 0, (&l1, &id1, None), Some(&s0), &clock, t0);
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);

        let t60 = t0 + Duration::from_millis(60);
        let (_, s0_at) = s0.report_for(&w0).expect("s0 report");
        let slow_end = clock.micros(s0_at) + 200_000;
        w0.set_status(WorkerStatus::Ready);
        monitor.apply_pushed_load(&w1, 0, &QueuedSample(1), t60);
        monitor.flush_pushed_for_test();
        let s60 = monitor.load_snapshot();
        let unwound = with_panic_on_no_window(|| {
            let _ = admitted.reported(&s60, &clock, t60);
        });
        assert!(unwound, "restate_expired must unwind on warn_of_no_window");
        assert!(limits_slow.open());
        assert!(admitted.valid_through.load(Acquire) <= slow_end);
        {
            let kept = admitted.kept.lock();
            assert_eq!(kept.workers[&k0].valid_through, slow_end);
            assert!(
                kept.expiries.contains(&(slow_end, k0)),
                "restate_expired unwind must keep remaining 200 ms expiry in expiries"
            );
        }

        let t201 = t0 + Duration::from_millis(201);
        monitor.apply_pushed_load(&w1, 0, &QueuedSample(2), t201);
        monitor.flush_pushed_for_test();
        let s201 = monitor.load_snapshot();
        assert_eq!(admitted.reported(&s201, &clock, t201), 0);
        assert!(
            !limits_slow.open(),
            "subsequent incremental publication at 201 ms must expire slow signal"
        );
        assert!(!limits_slow.book(Part::default(), FIRST));
        assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    }
}

#[test]
fn with_panic_on_no_window_resumes_unexpected_panic() {
    let err = catch_unwind(|| {
        let _ = with_panic_on_no_window(|| panic!("unrelated panic"));
    })
    .expect_err("unrelated panic must propagate instead of looking like warn_of_no_window");
    assert_eq!(
        err.downcast_ref::<&'static str>().copied(),
        Some("unrelated panic")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn join_deferred_warn_unwind_still_wakes_sibling_admission_fifo_ticket() {
    use std::{
        future::Future,
        pin::{pin, Pin},
        task::{Context, Poll, Waker},
    };

    use serde_json::json;

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::{
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            DecisionRefused, PlaceRequest, Ticket, Turn, Unplaced,
        },
        stages::registry::StageRegistry,
    };

    let poll_once = |fut: Pin<&mut dyn Future<Output = Turn>>| {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    };
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": "load.max_running",
                "metrics": [{ "name": "sent.requests" }],
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("adm_a");
    let adm_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 2,
                "metrics": [{ "name": "sent.requests" }],
            }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 500 }],
        },
    }))
    .expect("adm_b");
    document.generation = 1;
    document.admissions.insert("adm_a".to_owned(), adm_a);
    document.admissions.insert("adm_b".to_owned(), adm_b);
    let mut binding_a = document.bindings[0].clone();
    "model-a".clone_into(&mut binding_a.matcher.model);
    binding_a.admission = Some("adm_a".to_owned());
    let mut binding_b = document.bindings[0].clone();
    "model-b".clone_into(&mut binding_b.matcher.model);
    binding_b.admission = Some("adm_b".to_owned());
    document.bindings = vec![binding_a, binding_b];

    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let worker = <BasicWorkerBuilder>::new(url_of(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(vec![ModelCard::new("model-a"), ModelCard::new("model-b")])
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::NotReady);
    let worker: Arc<dyn Worker> = Arc::new(worker);

    let list_a1 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let list_b1 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    fn req_of<'a>(
        model: &'static str,
        list: &'a PublishedList,
        ticket: Option<Ticket>,
    ) -> PlaceRequest<'a> {
        PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
        }
    }

    assert!(
        engine.place(&req_of("model-a", &list_a1, None)).is_err(),
        "NotReady worker in A must not place"
    );
    let Err(Unplaced::Held(ticket_b)) =
        engine.place(&req_of("model-b", &list_b1, None)).map(|_| ())
    else {
        panic!("NotReady worker in B must hold FIFO ticket after staffing");
    };
    let mut staffed = Vec::new();
    engine.admission_load_limits(|u| staffed.push((u.admission.to_owned(), u.workers)));
    assert_eq!(
        staffed,
        vec![("adm_a".to_owned(), 0), ("adm_b".to_owned(), 0)]
    );
    let mut wait_b = pin!(engine.turn(ticket_b));
    assert_eq!(poll_once(wait_b.as_mut()), Poll::Pending);

    worker.set_status(WorkerStatus::Ready);
    let list_a2 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let mut join_result = None;
    let (unwound, fired) = with_no_window_panic_hook(|| {
        join_result = Some(engine.place(&req_of("model-a", &list_a2, None)).map(|_| ()));
    });
    assert!(
        !unwound && fired,
        "warn_of_no_window must fire inside InProcess::place and be caught as an engine fault"
    );
    assert_eq!(
        join_result,
        Some(Err(Unplaced::Refused(DecisionRefused::Faulted))),
        "fresh list join must unwind through StaffWake into InProcess::caught"
    );
    assert_eq!(
        poll_once(wait_b.as_mut()),
        Poll::Ready(Turn::Now),
        "B's queued FIFO ticket must wake immediately via StaffWake even when A's deferred warning unwinds"
    );
    drop(
        engine
            .place(&req_of("model-b", &list_b1, Some(ticket_b)))
            .expect("woken FIFO ticket in B must place immediately"),
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn decode_only_publication_with_expired_prefill_does_not_expose_mid_pass_owed_wake() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill = ready_worker(&url_of(0), MODEL);
    let decode = ready_worker(&url_of(1), MODEL);
    assert!(registry.register(Arc::clone(&prefill)).is_some());
    assert!(registry.register(Arc::clone(&decode)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&prefill, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let initial = monitor.load_snapshot();

    let mut admitted = Admitted::new(1);
    let rule_p = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        ..expiring_queued_and_sent(&mut admitted, 5.0)
    };
    let rule_d = LoadLimitRule {
        role: "decode",
        index: 0,
        pool: 1,
        ..queued_and_sent(5.0)
    };
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![rule_p, rule_d],
        Hold {
            enforce: true,
            ..COUNT_ONLY
        },
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pair");
    let p_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let d_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let p_ids = [worker_id(&*prefill)];
    let d_ids = [worker_id(&*decode)];
    admitted.staffed(
        &limits,
        0,
        (&p_list, &p_ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    admitted.staffed(
        &limits,
        1,
        (&d_list, &d_ids, None),
        Some(&initial),
        &clock,
        t0,
    );
    assert_eq!(admitted.reported(&initial, &clock, t0), 0);
    assert!(!limits.open(), "decode starts overloaded");
    limits.waits(true);
    assert!(!admitted.takes_owed());

    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(0), t_exp);
    monitor.flush_pushed_for_test();
    let decode_only = monitor.load_snapshot();

    let hook_admitted = Arc::clone(&admitted);
    let hook_limits = Arc::clone(&limits);
    let saw_mid_pass = Arc::new(AtomicBool::new(false));
    let saw_candidate = Arc::new(AtomicBool::new(false));
    let saw_owed = Arc::new(AtomicBool::new(false));
    let booked_expired = Arc::new(AtomicBool::new(false));
    let mid_flag = Arc::clone(&saw_mid_pass);
    let cand_flag = Arc::clone(&saw_candidate);
    let owed_flag = Arc::clone(&saw_owed);
    let booked_flag = Arc::clone(&booked_expired);
    super::after_restated(move || {
        look::at_the_look(move || {
            mid_flag.store(true, SeqCst);
            cand_flag.store(hook_limits.candidate(Part::default()), SeqCst);
            let owed = hook_admitted.takes_owed();
            owed_flag.store(owed, SeqCst);
            if owed {
                let booked = hook_limits.book(Part::default(), FIRST | DECODES);
                booked_flag.store(booked, SeqCst);
                if booked {
                    hook_limits.unbook(FIRST | DECODES);
                }
            }
        });
    });

    assert_eq!(admitted.reported(&decode_only, &clock, t_exp), 0);
    assert!(
        saw_mid_pass.load(SeqCst),
        "restate_expired must run prefill after decode-only publication"
    );
    assert!(
        saw_candidate.load(SeqCst),
        "decode-only publication must reopen decode before restate_expired runs"
    );
    assert!(
        !saw_owed.load(SeqCst),
        "decode-only publication must not expose takes_owed() before restate_expired removes expired prefill"
    );
    assert!(
        !booked_expired.load(SeqCst),
        "mid-pass wake must not book a FIFO pair against expired prefill capacity"
    );
    limits.waits(false);
    assert!(
        !limits.open(),
        "expired prefill must keep pair latch closed"
    );
    assert!(!limits.book(Part::default(), FIRST | DECODES));
}

#[tokio::test(flavor = "current_thread")]
async fn join_edge_log_panic_still_latches_later_admission_and_wakes_fifo_ticket() {
    use std::{
        future::Future,
        pin::{pin, Pin},
        task::{Context, Poll, Waker},
    };

    use serde_json::json;

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::{
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Ticket, Turn, Unplaced,
        },
        stages::registry::StageRegistry,
    };

    let poll_once = |fut: Pin<&mut dyn Future<Output = Turn>>| {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    };
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    let make_adm = |mode: Option<&str>| -> Admission {
        let mut scheduler = json!({
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 500 }],
        });
        if let Some(mode) = mode {
            scheduler["mode"] = json!(mode);
        }
        serde_json::from_value(json!({
            "load_limits": {
                "single": [{
                    "limit": 2,
                    "metrics": [{ "name": "sent.requests" }],
                }],
            },
            "scheduler": scheduler,
        }))
        .expect("admission")
    };
    document.generation = 1;
    document
        .admissions
        .insert("adm_a".to_owned(), make_adm(None));
    document
        .admissions
        .insert("adm_b".to_owned(), make_adm(Some("enforce")));
    document
        .admissions
        .insert("adm_c".to_owned(), make_adm(Some("enforce")));
    let make_binding = |model: &str, admission: &str| {
        let mut binding = document.bindings[0].clone();
        model.clone_into(&mut binding.matcher.model);
        binding.admission = Some(admission.to_owned());
        binding
    };
    document.bindings = vec![
        make_binding("model-a", "adm_a"),
        make_binding("model-b", "adm_b"),
        make_binding("model-c", "adm_c"),
    ];

    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let admitted = applied.engine().admitted().cloned().expect("admitted");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let worker = <BasicWorkerBuilder>::new(url_of(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(vec![
            ModelCard::new("model-a"),
            ModelCard::new("model-b"),
            ModelCard::new("model-c"),
        ])
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::NotReady);
    let worker: Arc<dyn Worker> = Arc::new(worker);

    let list_a1 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let list_b1 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let list_c1 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    fn req_of<'a>(
        model: &'static str,
        list: &'a PublishedList,
        priority: i32,
        ticket: Option<Ticket>,
    ) -> PlaceRequest<'a> {
        PlaceRequest {
            priority,
            ticket,
            ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
        }
    }

    assert!(engine
        .place(&req_of("model-a", &list_a1, -100, None))
        .is_err());
    let Err(Unplaced::Held(ticket_b)) = engine
        .place(&req_of("model-b", &list_b1, -100, None))
        .map(|_| ())
    else {
        panic!("NotReady worker in B must hold FIFO ticket after staffing");
    };
    assert!(engine.place(&req_of("model-c", &list_c1, 0, None)).is_err());

    let limits_c = admitted.load_limits(2, "model-c").expect("adm_c");
    assert!(!limits_c.open(), "adm_c latch must start closed");

    let mut wait_b = pin!(engine.turn(ticket_b));
    assert_eq!(poll_once(wait_b.as_mut()), Poll::Pending);

    worker.set_status(WorkerStatus::Ready);
    let list_a2 = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let before_faults = engine.upkeep_faults();
    let mut join_result = None;
    let (unwound, fired) = with_tracing_panic_hook("counts a worker again", || {
        join_result = Some(
            engine
                .place(&req_of("model-a", &list_a2, -100, None))
                .map(|_| ()),
        );
    });
    assert!(
        !unwound && fired,
        "edge log panic must fire and be contained inside LoadLimits::say"
    );
    assert_eq!(
        join_result,
        Some(Ok(())),
        "contained edge log panic during join must not fault the joining request"
    );
    assert_eq!(
        engine.upkeep_faults(),
        before_faults + 1,
        "contained edge log panic must still record an upkeep fault"
    );
    assert!(
        limits_c.open(),
        "later admission latch must be updated before edge logging runs"
    );
    assert_eq!(
        poll_once(wait_b.as_mut()),
        Poll::Ready(Turn::Now),
        "B's queued FIFO ticket must wake immediately even when A's edge log panics"
    );
    drop(
        engine
            .place(&req_of("model-b", &list_b1, -100, Some(ticket_b)))
            .expect("woken FIFO ticket in B must place immediately"),
    );
}

#[test]
fn non_join_edge_log_panic_still_latches_later_admission_and_preserves_owed_wake() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let worker = ready_worker(&url_of(0), MODEL);
    worker.set_status(WorkerStatus::NotReady);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "adm_a",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "adm_b",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, None)],
        Hold {
            enforce: true,
            ..COUNT_ONLY
        },
        [1],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("adm_a");
    let limits_b = admitted.load_limits(1, MODEL).expect("adm_b");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(&limits_a, 0, (&list, &ids, None), None, &clock, t0);
    admitted.staffed(&limits_b, 0, (&list, &ids, None), None, &clock, t0);
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    worker.set_status(WorkerStatus::Ready);
    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    let mut got = None;
    let (unwound, fired) = with_tracing_panic_hook("counts a worker again", || {
        got = Some(admitted.restated_of(&target, &clock, t0 + Duration::from_millis(10)));
    });
    assert!(
        !unwound && fired,
        "edge log panic must be contained inside LoadLimits::say"
    );
    assert_eq!(
        got,
        Some((true, 1)),
        "contained edge log panic must return the reopened wake and record the fault"
    );
    limits_b.waits(false);
    assert!(
        limits_b.open(),
        "later admission latch must be updated before edge logging panics"
    );
    assert!(
        !admitted.takes_owed(),
        "delivered wake must not remain owed"
    );
}

fn unstated_window_rule() -> LoadLimitRule {
    LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    }
}

fn sends_rule() -> LoadLimitRule {
    load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, None)
}

/// `adm_a` only counts under `rules_a`; `adm_b` enforces `rule_b`, so its waiters take a wake.
fn counting_beside_enforcing(
    admitted: &mut Admitted,
    rules_a: Vec<LoadLimitRule>,
    rule_b: LoadLimitRule,
) -> [Arc<LoadLimits>; 2] {
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit("adm_a", (i32::MIN, -1), rules_a, COUNT_ONLY, [0]);
    admitted.admit("adm_b", (i32::MIN, -1), vec![rule_b], enforce, [1]);
    [0, 1].map(|at| admitted.load_limits(at, MODEL).expect("admitted"))
}

fn pushed_monitor(workers: [&Arc<dyn Worker>; 2]) -> Arc<WorkerMonitor> {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        assert!(registry.register(Arc::clone(worker)).is_some());
    }
    let sink = Arc::new(IncrementalSink);
    Arc::new(WorkerMonitor::with_sink(registry, sink, 60, false, false))
}

fn takes_incremental_pass(admitted: &Admitted, loads: &LoadSnapshot) -> bool {
    let cursor = admitted.kept.lock().last_cursor;
    loads.changed_since(cursor).is_some()
}

fn deferred_warn_unwind_leaves_reopened_wake_owed(sweep: bool) {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let worker = ready_worker(&url_of(0), MODEL);
    worker.set_status(WorkerStatus::NotReady);
    let mut admitted = Admitted::new(2);
    let [limits_a, limits_b] =
        counting_beside_enforcing(&mut admitted, vec![unstated_window_rule()], sends_rule());
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(&limits_a, 0, (&list, &ids, None), None, &clock, t0);
    admitted.staffed(&limits_b, 0, (&list, &ids, None), None, &clock, t0);
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    worker.set_status(WorkerStatus::Ready);
    let t10 = t0 + Duration::from_millis(10);
    let unwound = with_panic_on_no_window(|| {
        if sweep {
            let _ = admitted.swept(&clock, t10);
        } else {
            let target = Target {
                id: ids[0],
                dp_rank: 0,
                ..Target::default()
            };
            let _ = admitted.restated_of(&target, &clock, t10);
        }
    });
    assert!(unwound, "adm_a's warn_of_no_window must unwind the pass");
    limits_b.waits(false);
    assert!(
        limits_b.open(),
        "adm_b's latch must be updated before the pass rethrows"
    );
    assert!(
        admitted.takes_owed(),
        "a non-join pass that unwinds must leave adm_b's reopened wake owed"
    );
}

#[test]
fn sweep_deferred_warn_unwind_leaves_reopened_wake_owed() {
    deferred_warn_unwind_leaves_reopened_wake_owed(true);
}

#[test]
fn targeted_deferred_warn_unwind_leaves_reopened_wake_owed() {
    deferred_warn_unwind_leaves_reopened_wake_owed(false);
}

#[test]
fn targeted_deferred_warn_unwind_leaves_earlier_workers_wake_owed() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let warned = ready_worker(&url_of(0), MODEL);
    let waited = ready_worker(&url_of(1), MODEL);
    warned.set_status(WorkerStatus::NotReady);
    waited.set_status(WorkerStatus::NotReady);
    let mut admitted = Admitted::new(2);
    let [limits_a, limits_b] =
        counting_beside_enforcing(&mut admitted, vec![unstated_window_rule()], sends_rule());
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&warned)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&waited)]);
    let (ids_a, ids_b) = ([worker_id(&*warned)], [worker_id(&*waited)]);
    admitted.staffed(&limits_a, 0, (&list_a, &ids_a, None), None, &clock, t0);
    admitted.staffed(&limits_b, 0, (&list_b, &ids_b, None), None, &clock, t0);
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    warned.set_status(WorkerStatus::Ready);
    waited.set_status(WorkerStatus::Ready);
    let target = Target {
        id: ids_b[0],
        dp_rank: 0,
        pair: Some(Pair {
            decode_id: ids_a[0],
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let unwound = with_panic_on_no_window(|| {
        let _ = admitted.restated_of(&target, &clock, t0 + Duration::from_millis(10));
    });
    assert!(
        unwound,
        "the decode worker's warn_of_no_window must unwind behind the first worker's restate"
    );
    limits_b.waits(false);
    assert!(limits_b.open());
    assert!(
        admitted.takes_owed(),
        "the wake of the worker restated first must stay owed when the next restate unwinds"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn incremental_visit_deferred_warn_unwind_leaves_reopened_wake_owed() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let shared = ready_worker(&url_of(0), MODEL);
    let other = ready_worker(&url_of(1), MODEL);
    shared.set_status(WorkerStatus::NotReady);
    let monitor = pushed_monitor([&shared, &other]);
    let mut admitted = Admitted::new(2);
    let [limits_a, limits_b] =
        counting_beside_enforcing(&mut admitted, vec![unstated_window_rule()], sends_rule());
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let ids = [worker_id(&*shared)];
    admitted.staffed(&limits_a, 0, (&list, &ids, None), None, &clock, t0);
    admitted.staffed(&limits_b, 0, (&list, &ids, None), None, &clock, t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t0), 0);
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    let t10 = t0 + Duration::from_millis(10);
    shared.set_status(WorkerStatus::Ready);
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(0), t10);
    monitor.flush_pushed_for_test();
    let s10 = monitor.load_snapshot();
    assert!(takes_incremental_pass(&admitted, &s10));
    let unwound = with_panic_on_no_window(|| {
        let _ = admitted.reported(&s10, &clock, t10);
    });
    assert!(unwound, "adm_a's warn_of_no_window must unwind the visit");
    limits_b.waits(false);
    assert!(limits_b.open());
    assert!(
        admitted.takes_owed(),
        "an incremental visit that unwinds must leave adm_b's reopened wake owed"
    );
}

/// The expired worker's restate unwinds in `restate_expired`, behind the visit of a publication.
/// `adm_b`'s room comes from the visited worker, or from the expired one that turns ready.
fn expired_restate_unwind_leaves_wake_owed(room_on_expired: bool) {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let fast = SignalColumn::new("fast", "tokens", 0, Some(50));
    let visited = ready_worker(&url_of(0), MODEL);
    let expired = ready_worker(&url_of(1), MODEL);
    expired.set_status(WorkerStatus::NotReady);
    let monitor = pushed_monitor([&visited, &expired]);
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&fast));
    let (rule_b, in_b) = if room_on_expired {
        (sends_rule(), &expired)
    } else {
        (queued_and_sent(5.0), &visited)
    };
    let [limits_a, limits_b] =
        counting_beside_enforcing(&mut admitted, two_max_running_rules(fast), rule_b);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&expired)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(in_b)]);
    let (ids_a, ids_b) = ([worker_id(&*expired)], [worker_id(&**in_b)]);

    let aged = WindowSignalSample {
        window: 0,
        values: vec![("fast", 0.0)],
    };
    monitor.apply_pushed_load(&visited, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&expired, 0, &aged, t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    admitted.staffed(&limits_a, 0, (&list_a, &ids_a, None), Some(&s0), &clock, t0);
    admitted.staffed(&limits_b, 0, (&list_b, &ids_b, None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    let t60 = t0 + Duration::from_millis(60);
    expired.set_status(WorkerStatus::Ready);
    monitor.apply_pushed_load(&visited, 0, &QueuedSample(0), t60);
    monitor.flush_pushed_for_test();
    let s60 = monitor.load_snapshot();
    assert!(takes_incremental_pass(&admitted, &s60));
    let unwound = with_panic_on_no_window(|| {
        let _ = admitted.reported(&s60, &clock, t60);
    });
    assert!(
        unwound,
        "the expired worker's warn_of_no_window must unwind restate_expired"
    );
    limits_b.waits(false);
    assert!(limits_b.open());
    assert!(
        admitted.takes_owed(),
        "room_on_expired={room_on_expired}: restate_expired that unwinds must leave the wake owed"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expired_restate_deferred_warn_unwind_leaves_visited_workers_wake_owed() {
    expired_restate_unwind_leaves_wake_owed(false);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expired_restate_deferred_warn_unwind_leaves_reopened_wake_owed() {
    expired_restate_unwind_leaves_wake_owed(true);
}

#[test]
fn sweep_restate_unwind_leaves_rebind_wake_owed() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut admitted = Admitted::new(1);
    admitted.admit("adm", (i32::MIN, -1), vec![sends_rule()], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("adm");
    let standing = ready_worker(&url_of(0), MODEL);
    let outgoing = ready_worker(&url_of(1), MODEL);
    outgoing.set_status(WorkerStatus::NotReady);
    let ids = [worker_id(&*outgoing)];
    let kept_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&standing)]);
    let dropped_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&outgoing)]);
    admitted.staffed(&limits, 0, (&kept_list, &ids, None), None, &clock, t0);
    admitted.staffed(&limits, 0, (&dropped_list, &ids, None), None, &clock, t0);
    drop(dropped_list);
    let key = (ids[0], 0);
    assert!(admitted.kept.lock().workers[&key].holds(&outgoing));
    assert!(!admitted.takes_owed());

    look::at_the_look(|| panic!("restate read"));
    let swept = catch_unwind(AssertUnwindSafe(|| {
        admitted.swept(&clock, t0 + Duration::from_secs(1));
    }));
    assert!(swept.is_err(), "the rebound worker's restate must unwind");
    assert!(
        admitted.kept.lock().workers[&key].holds(&standing),
        "the sweep must rebind the key to the standing list's worker"
    );
    assert!(
        admitted.takes_owed(),
        "the wake of the sweep's rebind must stay owed when the rebound worker's restate unwinds"
    );
}

fn edge_log_unwind_leaves_deadline_due_for_next_refresh(targeted: bool) {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let held = SignalColumn::new("held", "tokens", 0, Some(50));
    let worker = ready_worker(&url_of(0), MODEL);
    worker.set_status(WorkerStatus::NotReady);
    let mut admitted = Admitted::new(2);
    admitted.name_signals(std::slice::from_ref(&held));
    let aged = LoadLimitRule {
        signals: Box::from([(held, 1.0)]),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, None)
    };
    let [limits_a, limits_b] = counting_beside_enforcing(&mut admitted, vec![aged], sends_rule());
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    let sample = queued_snapshot(&[(0, 0)], t0);
    admitted.staffed(&limits_a, 0, (&list, &ids, None), Some(&sample), &clock, t0);
    admitted.staffed(&limits_b, 0, (&list, &ids, None), Some(&sample), &clock, t0);
    assert_eq!(
        admitted.valid_through.load(Acquire),
        clock.micros(t0) + 50_000
    );
    assert!(!limits_b.open());
    limits_b.waits(true);
    assert!(!admitted.takes_owed());

    worker.set_status(WorkerStatus::Ready);
    let t51 = t0 + Duration::from_millis(51);
    let mut got = None;
    let (unwound, fired) = with_tracing_panic_hook("counts a worker again", || {
        got = Some(if targeted {
            let target = Target {
                id: ids[0],
                dp_rank: 0,
                ..Target::default()
            };
            admitted.restated_of(&target, &clock, t51)
        } else {
            admitted.refresh(&clock, t51)
        });
    });
    assert!(
        !unwound && fired,
        "the 51 ms pass must contain adm_b's edge log panic inside LoadLimits::say"
    );
    assert_eq!(
        got,
        Some((true, 1)),
        "the 51 ms pass must return the reopened wake directly and record the fault"
    );
    assert_eq!(admitted.valid_through.load(Acquire), u64::MAX);
    assert_eq!(
        admitted.refresh(&clock, t0 + Duration::from_millis(52)),
        (false, 0)
    );
    limits_b.waits(false);
    assert!(limits_b.open());
}

#[test]
fn refresh_edge_log_unwind_leaves_deadline_due_and_next_refresh_returns_owed_wake() {
    edge_log_unwind_leaves_deadline_due_for_next_refresh(false);
}

#[test]
fn targeted_edge_log_unwind_leaves_deadline_due_and_next_refresh_returns_owed_wake() {
    edge_log_unwind_leaves_deadline_due_for_next_refresh(true);
}
