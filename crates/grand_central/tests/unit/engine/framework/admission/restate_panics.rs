//! Panic isolation for `Worker::url`, `routing_state`, `status`, and `metadata` during
//! admission report read and restate passes.

use std::{
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    test_support::{
        no_health_check, panicking_reads, panicking_reads_with, ready_worker,
        without_runtime_state, WorkerMonitor, WorkerRegistry, PANIC_METADATA, PANIC_ROUTING_STATE,
        PANIC_STATUS, PANIC_URL,
    },
    worker::{WorkerStatus, WorkerType},
};

use super::{
    load_limit, look, queued_and_sent, worker_id, Admitted, DecisionClock, IncrementalSink,
    LoadLimitRule, LoadLimits, OwnLimit, QueuedSample, Role, Target, WorkerId, WorkerVerdict,
    COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::{
        decision::Pair,
        framework::admission::{DeferredDrops, NOT_READY},
    },
    stages::cost_terms::{CostTerm, LoadField},
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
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
        (url_of(place), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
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

        let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
        let mut admitted = Admitted::new(2, max_age);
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

            let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
            let mut admitted = Admitted::new(1, max_age);
            admitted.admit(
                "batch",
                (i32::MIN, -1),
                vec![queued_and_sent(5.0)],
                COUNT_ONLY,
                [0],
            );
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
            let mut report_only = Admitted::new(1, max_age);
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

            // Expired-report incremental pass (`restate_expired` must not loop on panicker).
            let t4 = t3 + Duration::from_millis(50);
            monitor.apply_pushed_load(&workers[other], 0, &QueuedSample(10), t4);
            monitor.flush_pushed_for_test();
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4), 1);
            assert!(!load_limits.open(), "other worker overloaded at t4");
            let mut before_exp = Vec::new();
            admitted.uses(|u| before_exp.push((u.used, u.workers)));
            assert_eq!(before_exp, [(20.0, 2)]);

            let t_exp = t4 + MAX_AGE + Duration::from_secs(1);
            monitor.apply_pushed_load(&workers[2], 0, &QueuedSample(0), t_exp);
            monitor.flush_pushed_for_test();
            assert_eq!(
                admitted.reported(&monitor.load_snapshot(), &clock, t_exp),
                1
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
        let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
        let mut admitted = Admitted::new(2, max_age);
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
        let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
        let mut admitted = Admitted::new(1, max_age);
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

        let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
        let mut admitted = Admitted::new(1, max_age);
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
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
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
        let mut a = Admitted::new(1, max_age);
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

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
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
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "report_only",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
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
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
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
fn without_runtime_state_keeps_default_routing_state_vetoes() {
    let raw = ready_worker(&url_of(0), MODEL);
    raw.set_overloaded(true);
    let wrapped = without_runtime_state(Arc::clone(&raw));
    let state = wrapped.routing_state();
    assert_eq!(state.overloaded, wrapped.is_overloaded());
    assert!(
        !state.overloaded,
        "without_runtime_state must match Worker trait default"
    );
    assert!(
        !state.stalled,
        "without_runtime_state must match Worker trait default"
    );
}
