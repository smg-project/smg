use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::*;

fn count_oneshots<R>(f: impl FnOnce() -> R) -> (usize, R) {
    let before = ONESHOT_CREATIONS.with(std::cell::Cell::get);
    let result = f();
    let after = ONESHOT_CREATIONS.with(std::cell::Cell::get);
    (after - before, result)
}

#[test]
fn rejected_admissions_create_no_oneshot_channel() {
    let registry = Arc::new(RequestRegistry::default());

    let (created, admitted) = count_oneshots(|| registry.register("req-live"));
    assert_eq!(created, 1);
    let (live_req, _req_rx) = admitted.expect("fresh request admitted");

    let (created, admitted) = count_oneshots(|| registry.register_session("sess-live"));
    assert_eq!(created, 1);
    let (live_sess, _sess_rx) = admitted.expect("fresh session admitted");

    // Duplicate rejections under normal admission create zero oneshot channels.
    let (created, dup_req) = count_oneshots(|| registry.register("req-live"));
    assert_eq!(created, 0, "duplicate request must not allocate oneshot");
    assert_eq!(
        dup_req.err().expect("duplicate").code(),
        tonic::Code::AlreadyExists
    );

    let (created, dup_uncounted) = count_oneshots(|| registry.register_uncounted("req-live"));
    assert_eq!(
        created, 0,
        "duplicate uncounted request must not allocate oneshot"
    );
    assert_eq!(
        dup_uncounted.err().expect("duplicate").code(),
        tonic::Code::AlreadyExists
    );

    let (created, dup_sess) = count_oneshots(|| registry.register_session("sess-live"));
    assert_eq!(created, 0, "duplicate session must not allocate oneshot");
    assert_eq!(dup_sess.err(), Some(SessionRegisterError::Duplicate));

    // Warming rejections (fresh and duplicate) create zero oneshot channels; warmup id succeeds.
    registry.set_warming(true);
    let (created, warm_req) = count_oneshots(|| registry.register("req-warm-miss"));
    assert_eq!(
        created, 0,
        "warming-rejected request must not allocate oneshot"
    );
    let warm_err = warm_req.err().expect("warming refusal");
    assert_eq!(warm_err.code(), tonic::Code::Unavailable);
    assert_eq!(warm_err.message(), "servicer is warming up");

    let (created, warm_dup) = count_oneshots(|| registry.register("req-live"));
    assert_eq!(
        created, 0,
        "duplicate while warming must not allocate oneshot"
    );
    assert_eq!(
        warm_dup.err().expect("duplicate beats warming").code(),
        tonic::Code::AlreadyExists
    );

    let (created, warm_sess) = count_oneshots(|| registry.register_session("sess-warm-miss"));
    assert_eq!(
        created, 0,
        "warming-rejected session must not allocate oneshot"
    );
    assert_eq!(warm_sess.err(), Some(SessionRegisterError::WarmingUp));

    let (created, warm_own) =
        count_oneshots(|| registry.register(&format!("{WARMUP_REQUEST_ID_PREFIX}42")));
    assert_eq!(created, 1);
    drop(warm_own.expect("warmup request admitted"));

    // Draining rejections (fresh and duplicate) create zero oneshot channels.
    registry.set_accepting(false);
    let (created, drain_req) = count_oneshots(|| registry.register("req-drain-miss"));
    assert_eq!(
        created, 0,
        "draining-rejected request must not allocate oneshot"
    );
    let drain_err = drain_req.err().expect("draining refusal");
    assert_eq!(drain_err.code(), tonic::Code::Unavailable);
    assert_eq!(drain_err.message(), "servicer is draining");

    let (created, drain_dup) = count_oneshots(|| registry.register("req-live"));
    assert_eq!(
        created, 0,
        "duplicate while draining must not allocate oneshot"
    );
    assert_eq!(
        drain_dup.err().expect("duplicate beats draining").code(),
        tonic::Code::AlreadyExists
    );

    let (created, drain_sess) = count_oneshots(|| registry.register_session("sess-drain-miss"));
    assert_eq!(
        created, 0,
        "draining-rejected session must not allocate oneshot"
    );
    assert_eq!(drain_sess.err(), Some(SessionRegisterError::Draining));

    let (created, drain_sess_dup) = count_oneshots(|| registry.register_session("sess-live"));
    assert_eq!(
        created, 0,
        "duplicate session while draining must not allocate oneshot"
    );
    assert_eq!(drain_sess_dup.err(), Some(SessionRegisterError::Draining));

    drop(live_req);
    drop(live_sess);
    assert_eq!((registry.active(), registry.len()), (0, 0));
}

#[test]
fn stale_registration_drop_preserves_reused_id_for_requests_and_sessions() {
    let registry = Arc::new(RequestRegistry::default());

    // Request path: abort + ID reuse, then drop stale generation.
    let (req_gen0, mut req_rx0) = registry.register("shared-req").expect("gen 0");
    assert_eq!((registry.active(), registry.len()), (1, 1));
    assert_eq!(
        registry.abort(&["shared-req".to_string()]).expect("abort"),
        1
    );
    assert_eq!(req_rx0.try_recv(), Ok(CancelReason::Abort));
    assert_eq!((registry.active(), registry.len()), (1, 0));

    let (req_gen1, mut req_rx1) = registry.register("shared-req").expect("gen 1");
    assert_eq!((registry.active(), registry.len()), (2, 1));
    drop(req_gen0);
    assert_eq!(
        (registry.active(), registry.len()),
        (1, 1),
        "dropping stale request registration must keep newer generation"
    );
    assert_eq!(
        registry
            .register("shared-req")
            .err()
            .expect("gen 1 still active")
            .code(),
        tonic::Code::AlreadyExists
    );
    assert_eq!(
        registry
            .abort(&["shared-req".to_string()])
            .expect("abort gen 1"),
        1
    );
    assert_eq!(req_rx1.try_recv(), Ok(CancelReason::Abort));
    drop(req_gen1);
    assert_eq!((registry.active(), registry.len()), (0, 0));

    // Normal request drop removes its own generation.
    let (req_normal, _rx) = registry.register("normal-req").expect("normal");
    assert_eq!((registry.active(), registry.len()), (1, 1));
    drop(req_normal);
    assert_eq!((registry.active(), registry.len()), (0, 0));
    let (req_again, _rx) = registry.register("normal-req").expect("re-register");
    drop(req_again);

    // Session path: cancel_all + ID reuse, then drop stale generation.
    let mut shutdown_rx = registry.shutdown_receiver();
    let (sess_gen0, mut sess_rx0) = registry.register_session("shared-sess").expect("sess 0");
    assert_eq!((registry.active(), registry.len()), (0, 0));
    registry.cancel_all().expect("cancel_all");
    assert!(registry.is_shutting_down());
    assert_eq!(*shutdown_rx.borrow_and_update(), 1);
    assert_eq!(sess_rx0.try_recv(), Ok(CancelReason::Shutdown));

    registry.set_accepting(true);
    assert!(!registry.is_shutting_down());
    let (sess_gen1, mut sess_rx1) = registry.register_session("shared-sess").expect("sess 1");
    drop(sess_gen0);
    assert_eq!(
        registry.register_session("shared-sess").err(),
        Some(SessionRegisterError::Duplicate),
        "dropping stale session registration must keep newer generation"
    );
    registry.cancel_all().expect("cancel_all gen 1");
    assert_eq!(*shutdown_rx.borrow_and_update(), 2);
    assert_eq!(sess_rx1.try_recv(), Ok(CancelReason::Shutdown));
    drop(sess_gen1);

    // Normal session drop removes its own generation.
    registry.set_accepting(true);
    let (sess_normal, _srx) = registry.register_session("normal-sess").expect("normal");
    assert_eq!(
        registry.register_session("normal-sess").err(),
        Some(SessionRegisterError::Duplicate)
    );
    drop(sess_normal);
    let (sess_again, _srx) = registry
        .register_session("normal-sess")
        .expect("normal session freed on drop");
    drop(sess_again);
}

#[test]
fn concurrent_register_drop_abort_stress_holds_invariants() {
    let (done_tx, done_rx) = mpsc::channel();
    let driver = thread::spawn(move || {
        let registry = Arc::new(RequestRegistry::default());
        let shared_ids: Vec<String> = (0..8).map(|i| format!("hot-{i}")).collect();
        let rounds = 2_000usize;

        thread::scope(|scope| {
            for tid in 0..4usize {
                let registry = Arc::clone(&registry);
                let shared_ids = &shared_ids;
                scope.spawn(move || {
                    for i in 0..rounds {
                        let shared = &shared_ids[(i + tid) % shared_ids.len()];
                        if let Ok((reg, _rx)) = registry.register(shared) {
                            drop(reg);
                        }
                        let unique = format!("u-{tid}-{i}");
                        let (reg, _rx) =
                            registry.register(&unique).expect("unique id must register");
                        drop(reg);
                        if i % 4 == 0 {
                            let (uncounted, _rx) = registry
                                .register_uncounted(&format!("probe-{tid}-{i}"))
                                .expect("unique uncounted must register");
                            drop(uncounted);
                        }
                        if i % 8 == 0 {
                            if let Ok((sess, _rx)) = registry.register_session(shared) {
                                drop(sess);
                            }
                        }
                    }
                });
            }
            let aborter_registry = Arc::clone(&registry);
            let shared_ids = &shared_ids;
            scope.spawn(move || {
                for i in 0..rounds {
                    let target = &shared_ids[i % shared_ids.len()];
                    let _ = aborter_registry.abort(std::slice::from_ref(target));
                }
            });
        });

        assert_eq!(registry.len(), 0, "all request entries cleared after join");
        assert_eq!(
            registry.active(),
            0,
            "all active request lifetimes cleared after join"
        );
        let (req, _rx) = registry.register("hot-0").expect("re-register request");
        let (sess, _srx) = registry
            .register_session("hot-0")
            .expect("re-register session");
        drop(req);
        drop(sess);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("concurrent register/drop/abort stress finished within 10s");
    driver.join().expect("stress driver joined cleanly");
}

#[test]
#[ignore = "manual release perf measurement"]
#[expect(clippy::print_stderr, reason = "manual perf benchmark prints medians")]
fn register_drop_release_benchmark() {
    let ids: Vec<String> = (0..1024)
        .map(|i| format!("chatcmpl-0196e8c2-1a2b-7c3d-8e4f-{i:012}"))
        .collect();
    let iters = 200_000usize;

    let mut single_ns = Vec::new();
    for _ in 0..5 {
        let reg = Arc::new(RequestRegistry::default());
        let _ambient: Vec<_> = (0..64)
            .map(|i| {
                reg.register(&format!("ambient-req-{i:08}"))
                    .expect("ambient")
            })
            .collect();
        for i in 0..2_000 {
            let pair = reg.register(&ids[i & 1023]).expect("warmup");
            drop(pair);
        }
        let t0 = Instant::now();
        for i in 0..iters {
            let pair = reg.register(&ids[i & 1023]).expect("register");
            std::hint::black_box(&pair);
            drop(pair);
        }
        single_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    single_ns.sort_by(f64::total_cmp);

    let mut mt_ns = Vec::new();
    let per_thread = 50_000usize;
    for _ in 0..5 {
        let reg = Arc::new(RequestRegistry::default());
        let _ambient: Vec<_> = (0..64)
            .map(|i| {
                reg.register(&format!("ambient-req-{i:08}"))
                    .expect("ambient")
            })
            .collect();
        let t0 = Instant::now();
        thread::scope(|s| {
            for tid in 0..4usize {
                let reg = Arc::clone(&reg);
                let ids = &ids;
                s.spawn(move || {
                    let base = tid * 256;
                    for i in 0..per_thread {
                        let pair = reg.register(&ids[base + (i & 255)]).expect("register");
                        std::hint::black_box(&pair);
                        drop(pair);
                    }
                });
            }
        });
        mt_ns.push(t0.elapsed().as_nanos() as f64 / (per_thread * 4) as f64);
    }
    mt_ns.sort_by(f64::total_cmp);

    let mut rej_sess_ns = Vec::new();
    for _ in 0..5 {
        let reg = Arc::new(RequestRegistry::default());
        reg.set_accepting(false);
        let t0 = Instant::now();
        for i in 0..iters {
            let err = reg.register_session(&ids[i & 1023]).err();
            std::hint::black_box(err);
        }
        rej_sess_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    rej_sess_ns.sort_by(f64::total_cmp);

    let mut rej_req_ns = Vec::new();
    for _ in 0..5 {
        let reg = Arc::new(RequestRegistry::default());
        reg.set_accepting(false);
        let t0 = Instant::now();
        for i in 0..iters {
            let err = reg.register(&ids[i & 1023]).err();
            std::hint::black_box(err);
        }
        rej_req_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    rej_req_ns.sort_by(f64::total_cmp);

    eprintln!(
        "BENCH_1T_REG_DROP_NS: med={:.1} runs={:?}",
        single_ns[2],
        single_ns
            .iter()
            .map(|x| format!("{x:.1}"))
            .collect::<Vec<_>>()
    );
    eprintln!(
        "BENCH_4T_REG_DROP_NS: med={:.1} runs={:?}",
        mt_ns[2],
        mt_ns.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>()
    );
    eprintln!(
        "BENCH_REJ_SESS_DRAIN_NS: med={:.1} runs={:?}",
        rej_sess_ns[2],
        rej_sess_ns
            .iter()
            .map(|x| format!("{x:.1}"))
            .collect::<Vec<_>>()
    );
    eprintln!(
        "BENCH_REJ_REQ_DRAIN_NS: med={:.1} runs={:?}",
        rej_req_ns[2],
        rej_req_ns
            .iter()
            .map(|x| format!("{x:.1}"))
            .collect::<Vec<_>>()
    );
}
