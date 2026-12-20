//! Panic isolation for `Worker::url`, `routing_state`, `status`, and `metadata` during
//! admission report read and restate passes.

use std::{
    sync::{
        atomic::{AtomicU8, Ordering::SeqCst},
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
        no_health_check, panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry,
        PANIC_METADATA, PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_URL,
    },
    worker::{WorkerStatus, WorkerType},
};

use super::{
    load_limit, queued_and_sent, worker_id, Admitted, DecisionClock, IncrementalSink,
    LoadLimitRule, LoadLimits, OwnLimit, QueuedSample, Role, Target, WorkerId, WorkerVerdict,
    COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::{decision::Pair, framework::admission::NOT_READY},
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
        admitted.reported(&inc, &clock, t1);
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
        admitted.reported(&full, &clock, t2);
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
        admitted.staffed(
            &limits1,
            0,
            (&other_list, &other_ids, None),
            Some(&join_snap),
            &clock,
            t3,
        );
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
            admitted.reported(&inc1, &clock, t1);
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
            report_only.swept(&clock, t2);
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
            report_only.swept(&clock, t3);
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
            admitted.reported(&monitor.load_snapshot(), &clock, t4);
            assert!(!load_limits.open(), "other worker overloaded at t4");
            let mut before_exp = Vec::new();
            admitted.uses(|u| before_exp.push((u.used, u.workers)));
            assert_eq!(before_exp, [(20.0, 2)]);

            let t_exp = t4 + MAX_AGE + Duration::from_secs(1);
            monitor.apply_pushed_load(&workers[2], 0, &QueuedSample(0), t_exp);
            monitor.flush_pushed_for_test();
            admitted.reported(&monitor.load_snapshot(), &clock, t_exp);
            let mut counted = Vec::new();
            admitted.uses(|u| counted.push((u.used, u.workers)));
            assert_eq!(
                counted,
                [(10.0, 1)],
                "bit={panic_bit} panicker={panicker}: other worker's expired report must uncount in restate_expired"
            );
            assert_restating_even(&admitted, &load_limits, 0, &ids);

            // Refresh pass also completes when both reports are expired.
            let _ = admitted.refresh(&clock, t_exp + Duration::from_secs(1));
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
        admitted.reported(&next, &clock, t1);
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
        admitted.swept(&clock, t1 + Duration::from_secs(1));
        assert!(
            !limits_w.open(),
            "sweep must close latch when other goes NotReady"
        );
        workers[other].set_status(WorkerStatus::Ready);
        admitted.swept(&clock, t1 + Duration::from_secs(2));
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
        let _ = admitted.refresh(&clock, t1);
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
        admitted.swept(&clock, t2);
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
        let _ = admitted.restated_of(&target, &clock, t1 + Duration::from_millis(50));
        assert!(
            load_limits.open(),
            "bit={panic_bit}: restated_of must still restate decode and publish latch"
        );
        assert_restating_even(&admitted, &load_limits, 0, &prefill_ids);
        assert_restating_even(&admitted, &load_limits, 1, &decode_ids);
        masks[0].store(0, SeqCst);
    }
}
