//! Panic isolation for `Worker::url`, `routing_state`, `status`, and `metadata` during
//! admission report read and restate passes.

use std::{
    cell::RefCell,
    io,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use axum::{routing::get, Json, Router};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, RequestCompletionSink, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    test_support::{
        no_health_check, panicking_reads, panicking_reads_with, ready_worker,
        without_runtime_state, LoadReaders, WorkerMonitor, WorkerRegistry, PANIC_METADATA,
        PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_URL,
    },
    worker::{NamedValue, WorkerStatus, WorkerType},
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{
    expiring_queued_rule, index::rebind_scans, load_limit, load_panics::on_worker_load, look,
    measure::sizing, queued_and_sent, worker_id, Admitted, DecisionClock, IncrementalSink,
    LoadLimitRule, LoadLimits, OwnLimit, Part, QueuedSample, Role, Target, WorkerId, WorkerVerdict,
    COUNT_ONLY, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    document::spec::Needs,
    engine::{
        decision::Pair,
        framework::{
            admission::{at_the_suspended_merge, DeferredDrops, NOT_READY, UNREPORTED},
            Engine,
        },
    },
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
            admitted.reported(&inc, &clock, t1).1,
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
            admitted.reported(&full, &clock, t2).1,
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
                    (&other_list, None, &other_ids, None),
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
            assert_eq!(admitted.reported(&inc1, &clock, t1).1, 1);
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
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4).1, 0);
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
                admitted.reported(&post_exp, &clock, t_exp).1,
                1,
                "bit={panic_bit} panicker={panicker}: restate_expired panic must count one fault"
            );
            let mut counted = Vec::new();
            admitted.uses(|u| counted.push((u.used, u.workers)));
            assert_eq!(
                counted,
                [(10.0, 1)],
                "bit={panic_bit} panicker={panicker}: other worker's expired report must uncount in restate_expired"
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
        assert_eq!(admitted.reported(&next, &clock, t1).1, 1);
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
        let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let prefill_ids = [worker_id(&*prefill)];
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
        admitted
            .reported(
                &queued_snapshot(&[(0, 0), (1, 0)], t0 + Duration::from_millis(50)),
                &clock,
                t0 + Duration::from_millis(50)
            )
            .1,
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
        (&other_only, None, &[ids[1]], None),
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
    assert_eq!(admitted.reported(&initial, &clock, t0).1, 0);
    assert!(limits.open());

    // Case A: transient url() panic on w0 at P1; w0 heals; P2 only changes w2.
    let t1 = t0 + Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(10), t1);
    monitor.apply_pushed_load(&workers[1], 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    let p1 = monitor.load_snapshot();
    masks[0].store(PANIC_URL, SeqCst);
    assert_eq!(admitted.reported(&p1, &clock, t1).1, 1);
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
    assert_eq!(admitted.reported(&p2, &clock, t2).1, 0);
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
    assert_eq!(admitted.reported(&p3, &clock, t3).1, 1);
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn transient_url_panic_retains_published_snapshot_across_monitor_stop() {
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
    assert_eq!(admitted.reported(&initial, &clock, t0).1, 0);
    assert!(!limits.open());

    let t1 = t0 + Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[1], 0, &QueuedSample(9), t1);
    monitor.flush_pushed_for_test();
    let p_prime = monitor.load_snapshot();
    masks[1].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&p_prime, &clock, t1).1, 1);

    let t2 = t1 + Duration::from_millis(50);
    for w in &workers {
        monitor.apply_pushed_load(w, 0, &QueuedSample(0), t2);
    }
    monitor.flush_pushed_for_test();
    let p_idle = monitor.load_snapshot();
    masks[0].store(PANIC_URL, SeqCst);
    masks[1].store(PANIC_URL | PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&p_idle, &clock, t2).1, 3);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true)
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(true)
    );

    masks[0].store(0, SeqCst);
    masks[1].store(0, SeqCst);
    monitor.stop().await;
    let stopped = monitor.load_snapshot();
    assert!(
        stopped.is_empty(),
        "monitor stop must publish an empty snapshot"
    );
    let t3 = t2 + Duration::from_millis(50);
    assert_eq!(admitted.reported(&stopped, &clock, t3).1, 0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false),
        "non-suspended w0 must retain missed published idle snapshot across monitor stop"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false),
        "non-suspended w1 must retain missed published idle snapshot across monitor stop when restate also failed"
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
    assert_eq!(admitted.reported(&snap, &clock, t1).1, 1);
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
    assert_eq!(admitted.reported(&snap, &clock, t1).1, 1);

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
    assert_eq!(inc_admitted.reported(&p1, &clock, t1).1, 1);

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
    assert_eq!(admitted.reported(&initial, &clock, t0).1, 0);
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
    assert_eq!(report_only.reported(&initial, &clock, t0).1, 0);
    let ro_uses = || {
        let mut uses = Vec::new();
        report_only.uses(|u| uses.push((u.used, u.workers)));
        uses
    };
    assert_eq!(ro_uses(), [(10.0, 2)]);

    let t1 = t0 + Duration::from_secs(1);
    let p1 = queued_snapshot(&[(0, 10), (1, 10)], t1);
    masks[0].store(PANIC_URL, SeqCst);
    assert_eq!(admitted.reported(&p1, &clock, t1).1, 1);
    assert_eq!(report_only.reported(&p1, &clock, t1).1, 1);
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
        admitted
            .reported(&queued_snapshot(&[(1, 10)], t_w1), &clock, t_w1)
            .1,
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
    assert_eq!(inc_admitted.reported(&p0, &clock, t0).1, 0);

    monitor.apply_pushed_load(&inc_workers[1], 0, &QueuedSample(10), t_w1);
    monitor.flush_pushed_for_test();
    assert_eq!(
        inc_admitted
            .reported(&monitor.load_snapshot(), &clock, t_w1)
            .1,
        0
    );

    // Incremental publication for w0 before expiry panics in routing_state().
    monitor.apply_pushed_load(&inc_workers[0], 0, &QueuedSample(8), t_before);
    monitor.flush_pushed_for_test();
    let p_before = monitor.load_snapshot();
    inc_masks[0].store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(inc_admitted.reported(&p_before, &clock, t_before).1, 1);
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
        admitted
            .reported(&queued_snapshot(&[(0, 0)], t1), &clock, t1)
            .1,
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
async fn withdrawal_panic_before_expiry_preserves_unexpired_deadline_for_first_post_expiry_refresh()
{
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
    assert_eq!(admitted.reported(&p0, &clock, t0).1, 0);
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
    assert_eq!(admitted.reported(&withdrawn, &clock, t_before).1, 1);
    mask.store(0, SeqCst);

    // First post-expiry refresh must fire (not be parked to u64::MAX) and clear the stale verdict.
    let t_after = t0 + MAX_AGE + Duration::from_secs(1);
    assert_eq!(admitted.refresh(&clock, t_after), (false, 0));
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(0.0, 0)],
        "failed withdrawal before expiry must preserve unexpired deadline for post-expiry refresh"
    );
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
                        (&self.workers, None, &self.ids, None),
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
                        (&workers, None, &ids, None),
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

#[test]
fn nested_load_defer_only_drains_rebind_panic_payload_on_outermost_exit() {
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

    let x_new = ready_worker(&url_of(1), MODEL);
    let x_old = ready_worker(&url_of(1), MODEL);
    let id_x = worker_id(&*x_new);
    let list_x_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_new)]);
    let list_x_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_old)]);
    inner.staffed(
        &inner_limits,
        0,
        (&list_x_new, &[id_x], None),
        None,
        &clock,
        t0,
    );
    inner.staffed(
        &inner_limits,
        0,
        (&list_x_old, &[id_x], None),
        None,
        &clock,
        t0,
    );
    drop(list_x_old);

    let armed = Arc::new(AtomicBool::new(true));
    let panicked = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));

    let hook_outer = Arc::clone(&outer);
    let hook_clock = Arc::clone(&clock);
    let hook_armed = Arc::clone(&armed);
    let hook_panicked = Arc::clone(&panicked);
    let hook_locked = Arc::clone(&saw_locked);
    let hook_reentered = Arc::clone(&reentered);
    let _hook = super::at_the_rebind(move |_| {
        hook_panicked.store(true, SeqCst);
        panic_any(ReenterOnDrop {
            admitted: Arc::clone(&hook_outer),
            clock: Arc::clone(&hook_clock),
            at: t0 + Duration::from_secs(2),
            armed: Arc::clone(&hook_armed),
            saw_locked: Arc::clone(&hook_locked),
            reentered: Arc::clone(&hook_reentered),
        });
    });

    let mut callback_ran = 0usize;
    outer.uses(|_| {
        callback_ran += 1;
        let (deferred, faults) = inner.swept(&clock, t0 + Duration::from_secs(1));
        assert_eq!(
            faults, 1,
            "nested automatic rebind panic must count as one upkeep fault"
        );
        drop(deferred);
        assert!(
            !saw_locked.load(SeqCst),
            "inner sweep drop must not drop rebind panic payload while outer kept is locked"
        );
        assert_eq!(
            reentered.load(SeqCst),
            0,
            "rebind panic payload must stay deferred until outer LoadDefer exits"
        );
    });

    assert_eq!(callback_ran, 1);
    assert!(
        panicked.load(SeqCst),
        "nested automatic rebind panic must fire"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "rebind panic payload must not drop while outer kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "outermost LoadDefer exit must drop rebind panic payload and re-enter outer once"
    );
    assert!(
        inner.kept.lock().workers[&(id_x, 0)].rebind_failed,
        "failed automatic rebind must leave inner binding suspended"
    );
    assert_eq!(
        inner.swept(&clock, t0 + Duration::from_secs(3)).1,
        0,
        "recovered automatic rebind must report zero upkeep faults"
    );
    assert!(!inner.kept.lock().workers[&(id_x, 0)].rebind_failed);
    drop((outer_workers, list_x_new, x_old));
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn suspended_automatic_rebind_retains_newest_matching_snapshot_and_clears_on_replacement_or_retire(
) {
    let url_b = url_of(0);
    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_worker(0, None, Arc::clone(&mask_b));
    let wa = ready_worker(&url_b, MODEL);
    wa.set_status(WorkerStatus::NotReady);
    let wc = ready_worker(&url_b, MODEL);

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_for = |queued: i32, at: Instant, src: &Arc<dyn Worker>| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(at);
        LoadSnapshot::from_loads_with_sources_for_test(vec![(url_b.clone(), load)], |u| {
            (u == url_b).then(|| Arc::clone(src))
        })
    };
    let s_busy = snap_for(10, t0, &wb);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_pair = admitted.load_limits(1, "model-b").expect("pair");

    let id_b = worker_id(&*wb);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b = Arc::new(());
    let mut deferred = DeferredDrops::default();
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
        Some(&s_busy),
        (&clock, t0),
        &mut deferred,
    );
    assert_eq!(limits_a.pools[0].free[0].load(SeqCst), 0);

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(10)),
        &mut deferred,
    );
    drop((token_a, list_a));

    let s_idle = snap_for(0, t0 + Duration::from_secs(1), &wb);
    let s_idle_weak = Arc::downgrade(&s_idle);

    let p1 = ready_worker("http://pair-rebind-p1:8000", "model-b");
    let d1 = ready_worker("http://pair-rebind-d1:8000", "model-b");
    let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);
    let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d1)]);
    let ids_p1 = [worker_id(&*p1)];
    let ids_d1 = [worker_id(&*d1)];

    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults) = admitted.staffed_into_pools(
        &limits_pair,
        &[
            Some((0, (&list_p1, None, &ids_p1, None, 0))),
            Some((1, (&list_d1, None, &ids_d1, None, 0))),
        ],
        Some(&s_idle),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults, 1);
    drop(s_idle);

    let p2 = ready_worker("http://pair-rebind-p2:8000", "model-b");
    let d2 = ready_worker("http://pair-rebind-d2:8000", "model-b");
    let list_p2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p2)]);
    let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d2)]);
    let ids_p2 = [worker_id(&*p2)];
    let ids_d2 = [worker_id(&*d2)];
    let (_, faults2) = admitted.staffed_into_pools(
        &limits_pair,
        &[
            Some((0, (&list_p2, None, &ids_p2, None, 0))),
            Some((1, (&list_d2, None, &ids_d2, None, 0))),
        ],
        Some(&s_busy),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults2, 1);
    let retained_during_suspension = s_idle_weak.strong_count();

    mask_b.store(0, SeqCst);
    let (swept, sweep_faults) = admitted.swept(&clock, t0 + Duration::from_secs(2));
    drop(swept);
    assert_eq!(sweep_faults, 0);
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "recovery sweep must replay B's retained idle snapshot and count a free slot without another publication"
    );
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(uses, [(0.0, 1)]);
    assert_eq!(
        retained_during_suspension, 1,
        "newer idle snapshot for B must survive a second failing join carrying an older snapshot"
    );
    assert_eq!(
        s_idle_weak.strong_count(),
        0,
        "recovery sweep must drop retained snapshot once consumed"
    );

    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    let token_c = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_c, Some(Arc::downgrade(&token_c)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_secs(3)),
        &mut deferred,
    );
    let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a2 = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a2, Some(Arc::downgrade(&token_a2)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_secs(3)),
        &mut deferred,
    );
    drop((token_a2, list_a2));

    let s_b2 = snap_for(0, t0 + Duration::from_secs(4), &wb);
    let s_b2_weak = Arc::downgrade(&s_b2);
    let p3 = ready_worker("http://pair-rebind-p3:8000", "model-b");
    let list_p3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p3)]);
    let ids_p3 = [worker_id(&*p3)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults3) = admitted.staffed_into_pools(
        &limits_pair,
        &[Some((0, (&list_p3, None, &ids_p3, None, 0)))],
        Some(&s_b2),
        (&clock, t0 + Duration::from_secs(4)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults3, 1);
    drop(s_b2);
    assert_eq!(s_b2_weak.strong_count(), 1);

    drop((token_b, list_b));
    mask_b.store(0, SeqCst);
    let (swept_c, sweep_faults_c) = admitted.swept(&clock, t0 + Duration::from_secs(5));
    drop(swept_c);
    assert_eq!(sweep_faults_c, 0);
    assert_eq!(
        s_b2_weak.strong_count(),
        0,
        "replacing B with same-key C must drop B's retained snapshot"
    );
    let member_c = admitted
        .member_of(&limits_a, 0, (id_b, 0))
        .expect("replacement worker C member");
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "recovery sweep must open ready replacement worker C's queue under idle-missing enforcement"
    );
    assert_ne!(
        member_c.load.over.load(SeqCst) & UNREPORTED,
        0,
        "B's retained idle report must leave replacement worker C unreported"
    );
    assert!(
        admitted.kept.lock().workers[&(id_b, 0)].report.is_none(),
        "B's retained idle report must not populate replacement worker C's report"
    );
    let mut uses_c = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses_c.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses_c,
        [(0.0, 0)],
        "B's retained idle report must not leak onto replacement worker C"
    );

    let list_b_retire: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b_retire = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (
            &list_b_retire,
            Some(Arc::downgrade(&token_b_retire)),
            &[id_b],
            None,
        ),
        None,
        (&clock, t0 + Duration::from_secs(6)),
        &mut deferred,
    );
    drop((token_c, list_c));
    let list_a3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a3 = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a3, Some(Arc::downgrade(&token_a3)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_secs(6)),
        &mut deferred,
    );
    drop((token_a3, list_a3));

    let s_b3 = snap_for(0, t0 + Duration::from_secs(7), &wb);
    let s_b3_weak = Arc::downgrade(&s_b3);
    let p4 = ready_worker("http://pair-rebind-p4:8000", "model-b");
    let list_p4: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p4)]);
    let ids_p4 = [worker_id(&*p4)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults4) = admitted.staffed_into_pools(
        &limits_pair,
        &[Some((0, (&list_p4, None, &ids_p4, None, 0)))],
        Some(&s_b3),
        (&clock, t0 + Duration::from_secs(7)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults4, 1);
    drop(s_b3);
    assert_eq!(s_b3_weak.strong_count(), 1);

    drop((token_b_retire, list_b_retire));
    mask_b.store(0, SeqCst);
    let (swept_retire, sweep_faults_retire) = admitted.swept(&clock, t0 + Duration::from_secs(8));
    drop(swept_retire);
    assert_eq!(sweep_faults_retire, 0);
    assert_eq!(
        s_b3_weak.strong_count(),
        0,
        "retiring a suspended key must clear retry and drop its retained snapshot"
    );
    drop((
        deferred, list_p1, list_d1, list_p2, list_d2, list_p3, list_p4,
    ));
}

#[tokio::test]
async fn suspended_automatic_rebind_merges_newer_withdrawal_before_monitor_stop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url_b = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask_b = Arc::new(AtomicU8::new(0));
    let built_b = <BasicWorkerBuilder>::carrying(&ready_worker(&url_b, MODEL))
        .dp_config(1, 2)
        .build();
    let wb = panicking_reads(Arc::new(built_b), Arc::clone(&mask_b));
    let worker_url = wb.url().to_owned();
    let wa: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&ready_worker(&url_b, MODEL))
            .dp_config(1, 2)
            .build(),
    );
    wa.set_status(WorkerStatus::NotReady);

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_for = |queued: i32, at: Instant| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(at);
        load.loads[0].dp_rank = 1;
        LoadSnapshot::from_loads_with_sources_for_test(vec![(worker_url.clone(), load)], |u| {
            (u == worker_url).then(|| Arc::clone(&wb))
        })
    };
    let s_busy = snap_for(10, t0);
    let s_stale_idle = snap_for(0, t0 + Duration::from_millis(500));
    let s_idle = snap_for(0, t0 + Duration::from_secs(1));
    let s_idle_weak = Arc::downgrade(&s_idle);

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&wb)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&wb).is_none() && snap.update_for(&wb).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };
    let stale_pub = s_stale_idle
        .publication_at(&worker_url, wb.as_ref())
        .expect("stale idle pub");
    let idle_pub = s_idle
        .publication_at(&worker_url, wb.as_ref())
        .expect("idle pub");
    let withdrawn_pub = withdrawn
        .publication_at(&worker_url, wb.as_ref())
        .expect("withdrawn pub");
    assert!(
        withdrawn_pub > idle_pub && idle_pub > stale_pub,
        "withdrawal must carry a newer publication than retained and stale idle snapshots"
    );
    let withdrawn_weak = Arc::downgrade(&withdrawn);

    monitor.stop().await;
    let stopped = monitor.load_snapshot();
    assert!(
        stopped.is_empty(),
        "monitor stop must publish an empty snapshot"
    );
    drop(feed);
    drop(monitor);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_pair = admitted.load_limits(1, "model-b").expect("pair");

    let id_b = worker_id(&*wb);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b = Arc::new(());
    let mut deferred = DeferredDrops::default();
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
        Some(&s_busy),
        (&clock, t0),
        &mut deferred,
    );
    assert_eq!(limits_a.pools[0].free[0].load(SeqCst), 0);

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(10)),
        &mut deferred,
    );
    drop((token_a, list_a));

    let p1 = ready_worker("http://suspend-withdraw-p1:8000", "model-b");
    let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);
    let ids_p1 = [worker_id(&*p1)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults) = admitted.staffed_into_pools(
        &limits_pair,
        &[Some((0, (&list_p1, None, &ids_p1, None, 0)))],
        Some(&s_idle),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults, 1);
    drop(s_idle);
    assert_eq!(s_idle_weak.strong_count(), 1);

    assert_eq!(
        admitted
            .reported(&withdrawn, &clock, t0 + Duration::from_secs(2))
            .1,
        0
    );
    drop(withdrawn);
    assert_eq!(
        admitted
            .reported(&stopped, &clock, t0 + Duration::from_secs(3))
            .1,
        0
    );
    let idle_after_stop = s_idle_weak.strong_count();
    let withdrawn_after_stop = withdrawn_weak.strong_count();

    mask_b.store(0, SeqCst);
    let (swept, sweep_faults) = admitted.swept(&clock, t0 + Duration::from_secs(4));
    drop(swept);
    assert_eq!(sweep_faults, 0);
    let member_b = admitted
        .member_of(&limits_a, 0, (id_b, 1))
        .expect("recovered worker B member");
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "recovery sweep must open ready B's queue with no sends under idle-missing enforcement"
    );
    assert_ne!(
        member_b.load.over.load(SeqCst) & UNREPORTED,
        0,
        "recovery sweep must not resurrect withdrawn idle B after monitor stop"
    );
    assert!(
        admitted.kept.lock().workers[&(id_b, 1)].report.is_none(),
        "recovery sweep must leave withdrawn B without a report"
    );
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses,
        [(0.0, 0)],
        "withdrawn B must remain unreported after recovery sweep"
    );
    assert_eq!(
        idle_after_stop, 0,
        "newer withdrawal must replace older retained idle snapshot while suspended"
    );
    assert_eq!(
        withdrawn_after_stop, 1,
        "merged withdrawal must stay retained across empty monitor-stop snapshot"
    );
    assert_eq!(
        withdrawn_weak.strong_count(),
        0,
        "recovery sweep must release merged withdrawal snapshot once applied"
    );
    assert_eq!(
        admitted.kept.lock().workers[&(id_b, 1)].publication,
        withdrawn_pub,
        "recovery sweep must apply the merged withdrawal publication rather than dropping it unread"
    );
    assert_eq!(
        admitted
            .reported(&s_stale_idle, &clock, t0 + Duration::from_secs(5))
            .1,
        0
    );
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "replaying an older idle snapshot must keep ready B's queue open"
    );
    assert_ne!(
        member_b.load.over.load(SeqCst) & UNREPORTED,
        0,
        "replaying an older idle snapshot after withdrawal recovery must be ignored"
    );
    assert!(
        admitted.kept.lock().workers[&(id_b, 1)].report.is_none(),
        "replaying an older idle snapshot after withdrawal recovery must keep report absent"
    );
    assert_eq!(
        admitted.kept.lock().workers[&(id_b, 1)].publication,
        withdrawn_pub,
        "older idle snapshot must not overwrite applied withdrawal publication"
    );
    drop((deferred, list_p1, token_b, list_b));
    server.abort_all();
}

#[test]
fn nested_load_defer_defers_replayed_url_read_panic_payload_on_recovery_sweep() {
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

    let mut inner = Admitted::new(2);
    inner.admit(
        "inner",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::InFlight, 1.0), (QUEUED, 1.0)],
            5.0,
            None,
        )],
        COUNT_ONLY,
        [0],
    );
    inner.admit(
        "other",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let inner = Arc::new(inner);
    let inner_limits = inner.load_limits(0, MODEL).expect("inner");
    let other_limits = inner.load_limits(1, "model-b").expect("other");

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

    let armed = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let drop_outer = Arc::clone(&outer);
    let drop_clock = Arc::clone(&clock);
    let drop_armed = Arc::clone(&armed);
    let drop_locked = Arc::clone(&saw_locked);
    let drop_reentered = Arc::clone(&reentered);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if !drop_armed.load(SeqCst) {
            return;
        }
        if drop_outer.kept.is_locked() {
            drop_locked.store(true, SeqCst);
            return;
        }
        drop_armed.store(false, SeqCst);
        let _ = drop_outer.swept(&drop_clock, t0 + Duration::from_secs(3));
        drop_reentered.fetch_add(1, SeqCst);
    });

    let url_b = url_of(1);
    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads_with(ready_worker(&url_b, MODEL), Arc::clone(&mask_b), on_drop);
    let wa = ready_worker(&url_b, MODEL);
    wa.set_status(WorkerStatus::NotReady);
    let id_b = worker_id(&*wb);

    let snap_for = |queued: i32, at: Instant| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(at);
        LoadSnapshot::from_loads_with_sources_for_test(vec![(url_b.clone(), load)], |u| {
            (u == url_b).then(|| Arc::clone(&wb))
        })
    };
    let s_busy = snap_for(10, t0);
    let s_idle = snap_for(0, t0 + Duration::from_secs(1));

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b = Arc::new(());
    let mut deferred = DeferredDrops::default();
    inner.staffed_into(
        &inner_limits,
        0,
        (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
        Some(&s_busy),
        (&clock, t0),
        &mut deferred,
    );

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    inner.staffed_into(
        &inner_limits,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(10)),
        &mut deferred,
    );
    drop((token_a, list_a));

    let other_w = ready_worker("http://nested-replay-other:8000", "model-b");
    let other_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other_w)]);
    let other_ids = [worker_id(&*other_w)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, suspend_faults) = inner.staffed_into_pools(
        &other_limits,
        &[Some((0, (&other_list, None, &other_ids, None, 0)))],
        Some(&s_idle),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(suspend_faults, 1);
    drop(s_idle);

    mask_b.store(0, SeqCst);
    let hook_mask = Arc::clone(&mask_b);
    let hook_fired = Arc::new(AtomicBool::new(false));
    let hook_fired_clone = Arc::clone(&hook_fired);
    let _join_hook = super::on_join_runtime_state(move |_| {
        if !hook_fired_clone.swap(true, SeqCst) {
            hook_mask.store(PANIC_URL, SeqCst);
        }
    });
    armed.store(true, SeqCst);

    let mut callback_ran = 0usize;
    outer.uses(|_| {
        callback_ran += 1;
        let (swept, faults) = inner.swept(&clock, t0 + Duration::from_secs(2));
        assert_eq!(
            faults, 1,
            "nested replayed url() read panic must count as one local upkeep fault"
        );
        drop(swept);
        assert!(
            !saw_locked.load(SeqCst),
            "dropping inner sweep result must not drop caught read panic payload while outer kept is locked"
        );
        assert_eq!(
            reentered.load(SeqCst),
            0,
            "caught read panic payload must stay deferred until outer LoadDefer exits"
        );
    });

    assert_eq!(callback_ran, 1);
    assert!(
        hook_fired.load(SeqCst),
        "rebind_held must succeed and reach resolve_runtime before Held::read panics"
    );
    assert!(
        !inner.kept.lock().workers[&(id_b, 0)].rebind_failed,
        "rebind must have succeeded so the panic came from replayed Held::read"
    );
    assert!(
        !saw_locked.load(SeqCst),
        "caught read panic payload must not drop while outer kept is locked"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "outermost LoadDefer exit must drop caught read panic payload and re-enter outer once"
    );

    drop(_join_hook);
    mask_b.store(0, SeqCst);
    let (final_swept, final_faults) = inner.swept(&clock, t0 + Duration::from_secs(4));
    drop(final_swept);
    assert_eq!(final_faults, 0);
    let mut uses = Vec::new();
    inner.uses(|u| {
        if u.admission == "inner" {
            uses.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses,
        [(0.0, 1)],
        "retained idle snapshot must still replay after the nested read panic clears"
    );
    drop((deferred, outer_workers, other_list, token_b, list_b));
}

#[test]
fn suspended_rebind_preserves_retry_by_registration_across_duplicate_lists() {
    let url_b = "http://suspend-dup-b:8000";
    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads(ready_worker(url_b, MODEL), Arc::clone(&mask_b));
    let wc = ready_worker(url_b, MODEL);
    let wa = ready_worker(url_b, MODEL);
    wa.set_status(WorkerStatus::NotReady);
    let id_b = worker_id(&*wb);

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_for = |queued: i32, at: Instant, src: &Arc<dyn Worker>| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(at);
        LoadSnapshot::from_loads_with_sources_for_test(vec![(url_b.to_owned(), load)], |u| {
            (u == url_b).then(|| Arc::clone(src))
        })
    };
    let v1_idle = snap_for(0, t0, &wb);
    let v2_busy = snap_for(10, t0 + Duration::from_secs(1), &wb);
    let pub_1 = v1_idle
        .publication_at(url_b, wb.as_ref())
        .expect("v1 publication");
    let pub_2 = v2_busy
        .publication_at(url_b, wb.as_ref())
        .expect("v2 publication");
    assert!(pub_2 > pub_1);
    let v2_weak = Arc::downgrade(&v2_busy);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_pair = admitted.load_limits(1, "model-b").expect("pair");
    let mut deferred = DeferredDrops::default();

    let list_b1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b1 = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b1, Some(Arc::downgrade(&token_b1)), &[id_b], None),
        Some(&v2_busy),
        (&clock, t0),
        &mut deferred,
    );

    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    let token_c = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_c, Some(Arc::downgrade(&token_c)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(10)),
        &mut deferred,
    );

    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b2 = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b2, Some(Arc::downgrade(&token_b2)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(20)),
        &mut deferred,
    );

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(30)),
        &mut deferred,
    );
    drop((token_a, list_a));

    let other = ready_worker("http://suspend-dup-other:8000", "model-b");
    let other_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let other_ids = [worker_id(&*other)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults) = admitted.staffed_into_pools(
        &limits_pair,
        &[Some((0, (&other_list, None, &other_ids, None, 0)))],
        Some(&v2_busy),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults, 1);
    drop(v2_busy);
    assert_eq!(v2_weak.strong_count(), 1);

    drop((token_b1, list_b1));
    assert_eq!(
        admitted
            .reported(&v1_idle, &clock, t0 + Duration::from_secs(2))
            .1,
        0
    );
    let v2_after_delayed = v2_weak.strong_count();

    drop((token_c, list_c));
    mask_b.store(0, SeqCst);
    let (swept, sweep_faults) = admitted.swept(&clock, t0 + Duration::from_secs(3));
    drop(swept);
    assert_eq!(sweep_faults, 0);
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        0,
        "recovering B via B2 must replay retained busy v2 rather than delayed idle v1 from latest"
    );
    assert_eq!(
        admitted
            .verdicts(&limits_a, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(true),
        "recovered B2 must stay overloaded under v2"
    );
    assert_eq!(
        admitted.kept.lock().workers[&(id_b, 0)].publication,
        pub_2,
        "recovered B2 must carry v2 publication"
    );
    assert_eq!(
        v2_after_delayed, 1,
        "delayed v1 seeing C ahead of B2 must preserve B's retained v2"
    );
    assert_eq!(
        v2_weak.strong_count(),
        0,
        "recovery sweep must release v2 once applied"
    );
    drop((deferred, other_list, token_b2, list_b2));
}

#[test]
fn suspended_merge_defers_upgraded_worker_drop_past_outermost_kept_lock() {
    #[derive(Debug)]
    struct ReenterUsesOnDrop {
        admitted: Arc<Admitted>,
        saw_locked: Arc<AtomicBool>,
        uses_ran: Arc<AtomicUsize>,
    }

    impl RequestCompletionSink for ReenterUsesOnDrop {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for ReenterUsesOnDrop {
        fn drop(&mut self) {
            if self.admitted.is_locked() {
                self.saw_locked.store(true, SeqCst);
            }
            let mut seen = 0usize;
            self.admitted.uses(|_| seen += 1);
            self.uses_ran.fetch_add(seen.max(1), SeqCst);
        }
    }

    let run_case = |nested: bool| {
        let mut outer = Admitted::new(1);
        outer.admit(
            "outer",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let outer = Arc::new(outer);
        let outer_limits = outer.load_limits(0, MODEL).expect("outer");

        let mut inner = Admitted::new(2);
        inner.admit(
            "a",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        inner.admit(
            "pair",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let inner = Arc::new(inner);
        let limits_a = inner.load_limits(0, MODEL).expect("a");
        let limits_pair = inner.load_limits(1, "model-b").expect("pair");

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let outer_w = ready_worker("http://suspend-drop-outer:8000", MODEL);
        let outer_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&outer_w)]);
        let outer_ids = [worker_id(&*outer_w)];
        outer.staffed(
            &outer_limits,
            0,
            (&outer_list, &outer_ids, None),
            None,
            &clock,
            t0,
        );

        let target = if nested {
            Arc::clone(&outer)
        } else {
            Arc::clone(&inner)
        };
        let saw_locked = Arc::new(AtomicBool::new(false));
        let uses_ran = Arc::new(AtomicUsize::new(0));
        let url_b = "http://suspend-drop-b:8000";
        let inner_b = ready_worker(url_b, MODEL);
        inner_b.set_completion_sink(Some(Arc::new(ReenterUsesOnDrop {
            admitted: target,
            saw_locked: Arc::clone(&saw_locked),
            uses_ran: Arc::clone(&uses_ran),
        })));
        let mask_b = Arc::new(AtomicU8::new(0));
        let wb = panicking_reads(inner_b, Arc::clone(&mask_b));
        let wa = ready_worker(url_b, MODEL);
        wa.set_status(WorkerStatus::NotReady);
        let id_b = worker_id(&*wb);

        let snap_for = |queued: i32, at: Instant| {
            let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
            load.sampled_at = Some(at);
            LoadSnapshot::from_loads_with_sources_for_test(vec![(url_b.to_owned(), load)], |u| {
                (u == url_b).then(|| Arc::clone(&wb))
            })
        };
        let s_busy = snap_for(10, t0);
        let s_idle = snap_for(0, t0 + Duration::from_secs(1));

        let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
        let token_b = Arc::new(());
        let mut deferred = DeferredDrops::default();
        inner.staffed_into(
            &limits_a,
            0,
            (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
            Some(&s_busy),
            (&clock, t0),
            &mut deferred,
        );

        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
        let token_a = Arc::new(());
        inner.staffed_into(
            &limits_a,
            0,
            (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
            None,
            (&clock, t0 + Duration::from_millis(10)),
            &mut deferred,
        );
        drop(deferred);
        drop((token_a, list_a));

        let other = ready_worker("http://suspend-drop-other:8000", "model-b");
        let other_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let other_ids = [worker_id(&*other)];
        let mut deferred2 = DeferredDrops::default();
        mask_b.store(PANIC_URL, SeqCst);
        let (_, faults) = inner.staffed_into_pools(
            &limits_pair,
            &[Some((0, (&other_list, None, &other_ids, None, 0)))],
            Some(&s_busy),
            (&clock, t0 + Duration::from_secs(1)),
            &mut deferred2,
            (|_| true, |_| {}),
        );
        assert_eq!(faults, 1);
        drop(deferred2);

        assert_eq!(
            Arc::strong_count(&wb),
            2,
            "only local wb and list_b may strongly reference wb"
        );
        drop(wb);
        assert_eq!(Arc::strong_count(&list_b), 1);

        let (tx, rx) = mpsc::channel();
        let inner_run = Arc::clone(&inner);
        let outer_run = Arc::clone(&outer);
        let ran_in_cb = Arc::clone(&uses_ran);
        let handle = std::thread::spawn(move || {
            at_the_suspended_merge(move || drop((token_b, list_b)));
            if nested {
                outer_run.uses(|_| {
                    assert_eq!(
                        inner_run
                            .reported(&s_idle, &clock, t0 + Duration::from_secs(2))
                            .1,
                        0
                    );
                    assert_eq!(
                        ran_in_cb.load(SeqCst),
                        0,
                        "worker destructor must stay deferred until outer kept unlocks"
                    );
                });
            } else {
                let (deferred, faults) =
                    inner_run.reported(&s_idle, &clock, t0 + Duration::from_secs(2));
                assert_eq!(faults, 0);
                assert_eq!(
                    ran_in_cb.load(SeqCst),
                    0,
                    "worker destructor must stay deferred until caller releases reported drops"
                );
                drop(deferred);
            }
            assert!(
                ran_in_cb.load(SeqCst) >= 1,
                "nested={nested}: worker completion sink must run when outermost kept unlocks, not at thread exit"
            );
            let _ = tx.send(());
        });
        assert_ne!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "nested={nested}: reported deadlocked when worker completion sink called admission_load_limits during suspended merge"
        );
        handle.join().expect("worker thread must not panic");
        assert!(
            !saw_locked.load(SeqCst),
            "nested={nested}: worker completion sink must run after outermost kept unlocks"
        );
        assert!(
            uses_ran.load(SeqCst) >= 1,
            "nested={nested}: worker completion sink must have dropped and called uses"
        );
        drop((outer_list, other_list));
    };

    run_case(false);
    run_case(true);
}

#[tokio::test]
async fn suspended_retry_merges_withdrawal_across_publication_gap_before_republish() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url_b = format!("http://{}", listener.local_addr().expect("address"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask_b = Arc::new(AtomicU8::new(0));
    let built_b = <BasicWorkerBuilder>::carrying(&ready_worker(&url_b, MODEL))
        .dp_config(1, 2)
        .build();
    let wb = panicking_reads(Arc::new(built_b), Arc::clone(&mask_b));
    let worker_url = wb.url().to_owned();
    let wa: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::carrying(&ready_worker(&url_b, MODEL))
            .dp_config(1, 2)
            .build(),
    );
    wa.set_status(WorkerStatus::NotReady);

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let snap_for = |queued: i32, at: Instant| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(at);
        load.loads[0].dp_rank = 1;
        LoadSnapshot::from_loads_with_sources_for_test(vec![(worker_url.clone(), load)], |u| {
            (u == worker_url).then(|| Arc::clone(&wb))
        })
    };
    let s_busy = snap_for(10, t0);
    let s_stale_idle = snap_for(0, t0 + Duration::from_millis(500));
    let s_idle = snap_for(0, t0 + Duration::from_secs(1));
    let s_idle_weak = Arc::downgrade(&s_idle);

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&wb)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let withdrawn = loop {
        let snap = feed.borrow_and_update().clone();
        if snap.report_for(&wb).is_none() && snap.update_for(&wb).is_some() {
            break snap;
        }
        feed.changed().await.expect("withdrawal published");
    };
    let idle_pub = s_idle
        .publication_at(&worker_url, wb.as_ref())
        .expect("idle pub");
    let withdrawn_pub = withdrawn
        .publication_at(&worker_url, wb.as_ref())
        .expect("withdrawn pub");
    assert!(withdrawn_pub > idle_pub);
    let withdrawn_weak = Arc::downgrade(&withdrawn);

    monitor.stop().await;
    let stopped = monitor.load_snapshot();
    assert!(stopped.is_empty());
    drop(feed);
    drop(monitor);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_pair = admitted.load_limits(1, "model-b").expect("pair");

    let id_b = worker_id(&*wb);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b = Arc::new(());
    let mut deferred = DeferredDrops::default();
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
        Some(&s_busy),
        (&clock, t0),
        &mut deferred,
    );
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(10)),
        &mut deferred,
    );
    drop((token_a, list_a));

    let p1 = ready_worker("http://suspend-gap-p1:8000", "model-b");
    let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);
    let ids_p1 = [worker_id(&*p1)];
    mask_b.store(PANIC_URL, SeqCst);
    let (_, faults) = admitted.staffed_into_pools(
        &limits_pair,
        &[Some((0, (&list_p1, None, &ids_p1, None, 0)))],
        Some(&s_idle),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults, 1);
    drop(s_idle);
    assert_eq!(s_idle_weak.strong_count(), 1);

    // Drop B's last publication token while keeping its slice alive (publication gap).
    drop(token_b);
    assert_eq!(
        admitted
            .reported(&withdrawn, &clock, t0 + Duration::from_secs(2))
            .1,
        0
    );
    drop(withdrawn);
    assert_eq!(
        admitted
            .reported(&stopped, &clock, t0 + Duration::from_secs(3))
            .1,
        0
    );
    let idle_after_stop = s_idle_weak.strong_count();
    let withdrawn_after_stop = withdrawn_weak.strong_count();

    // Republish B before any sweep runs.
    mask_b.store(0, SeqCst);
    let token_b2 = Arc::new(());
    let (_, republish_faults) = admitted.staffed_into(
        &limits_a,
        0,
        (&list_b, Some(Arc::downgrade(&token_b2)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_secs(4)),
        &mut deferred,
    );
    assert_eq!(republish_faults, 0);
    let member_b = admitted
        .member_of(&limits_a, 0, (id_b, 1))
        .expect("republished worker B member");
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "republishing ready B after a publication-gap withdrawal must open its queue under idle-missing enforcement"
    );
    assert_ne!(
        member_b.load.over.load(SeqCst) & UNREPORTED,
        0,
        "republishing B after a publication-gap withdrawal must not resurrect stale idle capacity"
    );
    assert!(
        admitted.kept.lock().workers[&(id_b, 1)].report.is_none(),
        "republishing B after a publication-gap withdrawal must keep report absent"
    );
    let mut uses_gap = Vec::new();
    admitted.uses(|u| {
        if u.admission == "a" {
            uses_gap.push((u.used, u.workers));
        }
    });
    assert_eq!(
        uses_gap,
        [(0.0, 0)],
        "withdrawn B must remain uncounted across publication-gap republish"
    );
    assert_eq!(
        admitted.kept.lock().workers[&(id_b, 1)].publication,
        withdrawn_pub,
        "republishing B must apply the merged withdrawal publication across the publication gap"
    );
    assert_eq!(
        idle_after_stop, 0,
        "newer withdrawal must replace retained idle snapshot even during a publication gap"
    );
    assert_eq!(
        withdrawn_after_stop, 1,
        "merged publication-gap withdrawal must stay retained across empty monitor-stop snapshot"
    );
    assert_eq!(
        admitted
            .reported(&s_stale_idle, &clock, t0 + Duration::from_secs(5))
            .1,
        0
    );
    assert_eq!(
        limits_a.pools[0].free[0].load(SeqCst),
        1,
        "replaying an older idle snapshot after gap withdrawal recovery must keep ready B's queue open"
    );
    assert_ne!(
        member_b.load.over.load(SeqCst) & UNREPORTED,
        0,
        "older idle snapshot after gap withdrawal recovery must stay ignored"
    );
    assert!(
        admitted.kept.lock().workers[&(id_b, 1)].report.is_none(),
        "older idle snapshot after gap withdrawal recovery must keep report absent"
    );
    assert_eq!(
        admitted.kept.lock().workers[&(id_b, 1)].publication,
        withdrawn_pub
    );
    drop((deferred, list_p1, token_b2, list_b));
    server.abort_all();
}

#[test]
fn failed_automatic_rebind_does_not_scan_unrelated_live_lists() {
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "a",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits_a = admitted.load_limits(0, MODEL).expect("a");
    let limits_other = admitted.load_limits(1, "model-other").expect("other");
    let limits_empty = admitted.load_limits(1, "model-empty").expect("empty");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let url_b = "http://rebind-no-scan-b:8000";
    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads(ready_worker(url_b, MODEL), Arc::clone(&mask_b));
    let wa = ready_worker(url_b, MODEL);
    wa.set_status(WorkerStatus::NotReady);
    let id_b = worker_id(&*wb);

    let mut load = one_rank_load_reqs_only(10, 0.0, 0.0);
    load.sampled_at = Some(t0);
    let s_busy =
        LoadSnapshot::from_loads_with_sources_for_test(vec![(url_b.to_owned(), load)], |u| {
            (u == url_b).then(|| Arc::clone(&wb))
        });
    let busy_pub = s_busy
        .publication_at(url_b, wb.as_ref())
        .expect("busy publication");

    let list_b1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b1 = Arc::new(());
    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let token_b2 = Arc::new(());
    let mut deferred = DeferredDrops::default();
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b1, Some(Arc::downgrade(&token_b1)), &[id_b], None),
        Some(&s_busy),
        (&clock, t0),
        &mut deferred,
    );
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_b2, Some(Arc::downgrade(&token_b2)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(1)),
        &mut deferred,
    );
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let token_a = Arc::new(());
    admitted.staffed_into(
        &limits_a,
        0,
        (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
        None,
        (&clock, t0 + Duration::from_millis(2)),
        &mut deferred,
    );

    // Staff 64 unrelated live lists across the fleet while A remains live and bound.
    let mut unrelated = Vec::with_capacity(64);
    for i in 0..64 {
        let w = ready_worker(&format!("http://unrelated-live-{i}:8000"), "model-other");
        let id = worker_id(&*w);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([w]);
        let token = Arc::new(());
        admitted.staffed_into(
            &limits_other,
            0,
            (&list, Some(Arc::downgrade(&token)), &[id], None),
            None,
            (&clock, t0 + Duration::from_millis(10 + i as u64)),
            &mut deferred,
        );
        unrelated.push((list, token));
    }

    // Now expire A and trigger an unrelated cold join (fresh empty-pool cell) while B panics.
    drop((token_a, list_a));
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let empty_token = Arc::new(());
    mask_b.store(PANIC_URL, SeqCst);
    let before = rebind_scans();
    let (_, faults) = admitted.staffed_into_pools(
        &limits_empty,
        &[Some((0, (&empty, Some(&empty_token), &[], None, 0)))],
        Some(&s_busy),
        (&clock, t0 + Duration::from_secs(1)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults, 1);
    assert_eq!(
        rebind_scans() - before,
        2,
        "a failed automatic rebind must search the two lists of the key's own pool, never the 64 unrelated live lists"
    );

    // Repeat with another fresh empty-pool cold join while B remains persistently suspended.
    let empty_token2 = Arc::new(());
    let before = rebind_scans();
    let (_, faults2) = admitted.staffed_into_pools(
        &limits_empty,
        &[Some((0, (&empty, Some(&empty_token2), &[], None, 0)))],
        Some(&s_busy),
        (&clock, t0 + Duration::from_secs(2)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    assert_eq!(faults2, 1);
    assert_eq!(
        rebind_scans() - before,
        1,
        "a repeated failure must search only the list it retries: the key's registrations are kept"
    );

    mask_b.store(0, SeqCst);
    let (swept, sweep_faults) = admitted.swept(&clock, t0 + Duration::from_secs(3));
    drop(swept);
    assert_eq!(sweep_faults, 0);
    {
        let kept = admitted.kept.lock();
        let held = &kept.workers[&(id_b, 0)];
        assert!(held.holds(&wb), "the healed rebind must bind B");
        assert_eq!(
            held.publication, busy_pub,
            "the registrations kept across both failures must replay B's retained report"
        );
    }
    drop((
        deferred,
        empty_token,
        empty_token2,
        empty,
        unrelated,
        token_b1,
        list_b1,
        token_b2,
        list_b2,
    ));
}

#[test]
fn whole_pass_defers_upgraded_list_drop_past_outermost_kept_lock() {
    #[derive(Debug)]
    struct ReenterUsesOnDrop {
        admitted: Arc<Admitted>,
        saw_locked: Arc<AtomicBool>,
        uses_ran: Arc<AtomicUsize>,
    }

    impl RequestCompletionSink for ReenterUsesOnDrop {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for ReenterUsesOnDrop {
        fn drop(&mut self) {
            if self.admitted.is_locked() {
                self.saw_locked.store(true, SeqCst);
            }
            let mut seen = 0usize;
            self.admitted.uses(|_| seen += 1);
            self.uses_ran.fetch_add(seen.max(1), SeqCst);
        }
    }

    for (via_join, nested) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut outer = Admitted::new(1);
        outer.admit(
            "outer",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let outer = Arc::new(outer);
        let outer_limits = outer.load_limits(0, MODEL).expect("outer");

        let mut inner = Admitted::new(2);
        inner.admit(
            "a",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        inner.admit(
            "other",
            (i32::MIN, -1),
            vec![queued_and_sent(5.0)],
            COUNT_ONLY,
            [0],
        );
        let inner = Arc::new(inner);
        let limits_a = inner.load_limits(0, MODEL).expect("a");
        let limits_other = inner.load_limits(1, "model-b").expect("other");

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let outer_w = ready_worker("http://whole-pass-drop-outer:8000", MODEL);
        let outer_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&outer_w)]);
        let outer_ids = [worker_id(&*outer_w)];
        outer.staffed(
            &outer_limits,
            0,
            (&outer_list, &outer_ids, None),
            None,
            &clock,
            t0,
        );

        let target = if nested {
            Arc::clone(&outer)
        } else {
            Arc::clone(&inner)
        };
        let saw_locked = Arc::new(AtomicBool::new(false));
        let uses_ran = Arc::new(AtomicUsize::new(0));
        let url_b = "http://whole-pass-drop-b:8000";
        let inner_b = ready_worker(url_b, MODEL);
        inner_b.set_completion_sink(Some(Arc::new(ReenterUsesOnDrop {
            admitted: target,
            saw_locked: Arc::clone(&saw_locked),
            uses_ran: Arc::clone(&uses_ran),
        })));
        let mask_b = Arc::new(AtomicU8::new(0));
        let wb = panicking_reads(inner_b, Arc::clone(&mask_b));
        let wa = ready_worker(url_b, MODEL);
        wa.set_status(WorkerStatus::NotReady);
        let id_b = worker_id(&*wb);

        let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
        let token_b = Arc::new(());
        let mut deferred = DeferredDrops::default();
        inner.staffed_into(
            &limits_a,
            0,
            (&list_b, Some(Arc::downgrade(&token_b)), &[id_b], None),
            None,
            (&clock, t0),
            &mut deferred,
        );
        let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
        let token_a = Arc::new(());
        inner.staffed_into(
            &limits_a,
            0,
            (&list_a, Some(Arc::downgrade(&token_a)), &[id_b], None),
            None,
            (&clock, t0 + Duration::from_millis(10)),
            &mut deferred,
        );
        drop(deferred);
        drop((token_a, list_a));

        assert_eq!(Arc::strong_count(&wb), 2);
        drop(wb);
        assert_eq!(Arc::strong_count(&list_b), 1);

        mask_b.store(PANIC_URL, SeqCst);
        let other = ready_worker("http://whole-pass-drop-other:8000", "model-b");
        let other_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let other_ids = [worker_id(&*other)];

        let (tx, rx) = mpsc::channel();
        let inner_run = Arc::clone(&inner);
        let outer_run = Arc::clone(&outer);
        let ran_in_cb = Arc::clone(&uses_ran);
        let other_run = Arc::clone(&other_list);
        let limits_other_run = Arc::clone(&limits_other);
        let handle = std::thread::spawn(move || {
            let mut drop_pair = Some((token_b, list_b));
            let _hook = super::at_the_rebind(move |_| drop(drop_pair.take()));
            let run_pass = || {
                if via_join {
                    let mut join_deferred = DeferredDrops::default();
                    let (_, faults) = inner_run.staffed_into_pools(
                        &limits_other_run,
                        &[Some((0, (&other_run, None, &other_ids, None, 0)))],
                        None,
                        (&clock, t0 + Duration::from_secs(1)),
                        &mut join_deferred,
                        (|_| true, |_| {}),
                    );
                    assert_eq!(faults, 1);
                    drop(join_deferred);
                } else {
                    let (swept, faults) = inner_run.swept(&clock, t0 + Duration::from_secs(1));
                    assert_eq!(faults, 1);
                    drop(swept);
                }
            };
            if nested {
                outer_run.uses(|_| {
                    run_pass();
                    assert_eq!(
                        ran_in_cb.load(SeqCst),
                        0,
                        "via_join={via_join} nested=true: worker destructor must stay deferred until outer kept unlocks"
                    );
                });
            } else {
                run_pass();
            }
            assert!(
                ran_in_cb.load(SeqCst) >= 1,
                "via_join={via_join} nested={nested}: worker completion sink must run when outermost kept unlocks, not at thread exit"
            );
            let _ = tx.send(());
        });
        assert_ne!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "via_join={via_join} nested={nested}: whole pass deadlocked when worker completion sink called uses"
        );
        handle.join().expect("worker thread must not panic");
        assert!(
            !saw_locked.load(SeqCst),
            "via_join={via_join} nested={nested}: worker completion sink must run after outermost kept unlocks"
        );
        drop((outer_list, other_list));
    }
}

#[test]
fn retained_report_retry_readiness_panic_keeps_zero_counted_utilization_at_one() {
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_worker(0, None, Arc::clone(&mask));
    let other = ready_worker("http://other-retry-usage:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let others: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let id = worker_id(&*worker);
    let other_id = worker_id(&*other);

    let mut admitted = Admitted::new(2);
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [1],
    );
    let mut engine = Engine::new(Vec::new(), Vec::new(), 0, Needs::default());
    engine.admit(admitted);
    let admitted = engine.admitted().expect("admitted");
    let limits = admitted.load_limits(0, MODEL).expect("mixed");
    let other_limits = admitted.load_limits(1, MODEL).expect("other");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, t0);
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    assert_ne!(member.load.over.load(SeqCst) & UNREPORTED, 0);

    let render_ratio = |engine: &Engine| -> String {
        let mut page = String::new();
        engine.render_series(&[], &mut page);
        page.lines()
            .find(|line| {
                line.starts_with("smg_policy_admission_load_limit_use_ratio{admission=\"mixed\",")
            })
            .expect("mixed use_ratio row")
            .to_owned()
    };
    let mixed_use = |admitted: &Admitted| -> Vec<(f64, f64, u32)> {
        let mut uses = Vec::new();
        admitted.uses(|u| {
            if u.admission == "mixed" {
                uses.push((u.used, u.ceiling, u.workers));
            }
        });
        uses
    };
    let ratio_row = |value: &str| {
        format!(
            "smg_policy_admission_load_limit_use_ratio{{admission=\"mixed\",model=\"{MODEL}\",role=\"single\",load_limit=\"0\"}} {value}"
        )
    };
    assert_eq!(mixed_use(admitted), [(0.0, 0.0, 0)]);
    assert_eq!(render_ratio(&engine), ratio_row("1"));

    let t1 = t0 + Duration::from_secs(1);
    let snap = queued_snapshot(&[(0, 2)], t1);
    mask.store(PANIC_URL, SeqCst);
    let mut deferred = DeferredDrops::default();
    let (_, faults) = admitted.staffed_into_pools(
        &other_limits,
        &[Some((0, (&others, None, &[other_id], None, 0)))],
        Some(&snap),
        (&clock, t1),
        &mut deferred,
        (|_| true, |_| {}),
    );
    drop(deferred);
    assert_eq!(faults, 1);
    {
        let kept = admitted.kept.lock();
        assert!(kept.workers[&(id, 0)].report.is_none());
        assert!(
            kept.retry
                .get(&(id, 0))
                .is_some_and(|snaps| snaps.iter().any(|(.., kept)| kept.is_some())),
            "url() panic must retain the unread snapshot for retry"
        );
    }

    let t2 = t0 + Duration::from_secs(2);
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t2);
    drop(deferred);
    assert_eq!(faults, 1);
    assert_ne!(
        member.load.over.load(SeqCst) & UNREPORTED,
        0,
        "readiness panic before restate must leave UNREPORTED set"
    );
    assert_eq!(
        render_ratio(&engine),
        ratio_row("1"),
        "zero counted workers must report utilization 1.0 instead of 0.0 after a readiness panic"
    );
    assert_eq!(
        mixed_use(admitted),
        [(0.0, 0.0, 0)],
        "zero counted workers must not inherit the prior idle ceiling after a failed readiness read"
    );

    let t3 = t0 + Duration::from_secs(3);
    mask.store(0, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t3);
    drop(deferred);
    assert_eq!(faults, 0);
    assert_eq!(member.load.over.load(SeqCst) & UNREPORTED, 0);
    assert_eq!(mixed_use(admitted), [(2.0, 5.0, 1)]);
    assert_eq!(render_ratio(&engine), ratio_row("0.4"));
}
