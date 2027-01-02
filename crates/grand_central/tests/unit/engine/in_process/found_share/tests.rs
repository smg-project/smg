use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    load::state::one_rank_load,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};

use super::FoundShare;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{
            membership::tests::{handed, registry},
            task::tests::{publish_reports, publish_reports_with_workers, take_load_receiver, url},
            InProcess,
        },
        DecisionEngine,
    },
    stages::registry::StageRegistry,
};

fn standalone_engine() -> &'static InProcess {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("valid standalone spec");
    let catalog = StageRegistry::builtin().finding_share();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn load_reports(running: i32, waiting: i32) -> HashMap<String, WorkerLoadResponse> {
    (0..2)
        .map(|at| {
            let mut resp = one_rank_load(0, 0.0, 0.0);
            resp.loads[0].num_running_reqs = running;
            resp.loads[0].num_waiting_reqs = waiting;
            (url(at), resp)
        })
        .collect()
}

fn feed_each(
    engine: &InProcess,
    own: [usize; 2],
    reports: &HashMap<String, WorkerLoadResponse>,
    start: Instant,
    seconds: u64,
) {
    let reg = registry(2);
    for (worker, count) in reg.get_all().into_iter().zip(own) {
        (0..count).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));
    for second in 0..=seconds {
        publish_reports(engine, reports);
        engine.sweep(start + Duration::from_secs(second));
    }
}

fn window_end(own: u64, reported: u64) -> Option<f64> {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let mut last = None;
    for second in 0..=5 {
        last = share.read(own, reported, false, start + Duration::from_secs(second));
    }
    last
}

fn said_over(phases: &[(u64, u64, u64)]) -> Vec<String> {
    let (start, mut share, mut second) = (Instant::now(), FoundShare::default(), 0_u64);
    let said = logged(|| {
        for &(own, reported, windows) in phases {
            for _ in 0..windows {
                for _ in 0..6 {
                    let _ = share.read(own, reported, false, start + Duration::from_secs(second));
                    second += 1;
                }
            }
        }
    });
    said.lines()
        .filter(|line| line.contains(" WARN "))
        .map(str::to_owned)
        .collect()
}

#[test]
fn a_gateway_alone_estimates_its_share_from_worker_load_reports() {
    let start = Instant::now();
    for (own, running, expected) in [
        ([16, 16], 32, 0.5),
        ([2, 2], 32, 1.0 / 16.0),
        ([12, 12], 20, 0.6),
        ([8, 8], 20, 0.4),
    ] {
        let engine = standalone_engine();
        feed_each(engine, own, &load_reports(running, 0), start, 5);
        assert!(
            (engine.found_share_for_test() - expected).abs() < 1e-9,
            "own={own:?} running={running}: expected {expected}, got {}",
            engine.found_share_for_test()
        );
    }
}

#[test]
fn a_found_share_moves_on_no_read_alone() {
    let engine = standalone_engine();
    feed_each(engine, [8, 8], &load_reports(32, 0), Instant::now(), 0);
    assert_eq!(engine.found_share_for_test(), 1.0);
    let mut share = FoundShare::default();
    let start = Instant::now();
    assert_eq!(share.read(16, 64, false, start), None);
    assert_eq!(
        share.read(16, 64, false, start + Duration::from_secs(4)),
        None
    );
    assert_eq!(
        share.read(16, 64, false, start + Duration::from_secs(5)),
        Some(0.25)
    );
}

#[test]
fn a_found_share_clamps_to_a_64th_floor_and_whole_ceiling() {
    assert_eq!(window_end(1, 1000), Some(1.0 / 64.0));
    assert_eq!(window_end(100, 32), Some(1.0));
}

#[test]
fn a_found_share_stays_put_under_16_at_startup_and_recovers_upward_when_peers_leave() {
    assert_eq!(window_end(1, 15), None);
    assert_eq!(window_end(2, 10), None);

    let (start, mut share) = (Instant::now(), FoundShare::default());
    let mut run_window = |from: u64, own: u64, rep: u64| {
        let mut out = None;
        for d in 0..=5 {
            if let Some(s) = share.read(own, rep, false, start + Duration::from_secs(from + d)) {
                out = Some(s);
            }
        }
        out
    };
    assert_eq!(run_window(0, 8, 128), Some(1.0 / 16.0));
    assert_eq!(
        run_window(6, 8, 8),
        Some(1.0),
        "after 15 peers leave, own == reported == 8 < 16 recovers to 1.0"
    );
    assert_eq!(
        run_window(12, 4, 8),
        None,
        "after recovering to 1.0, a later light window must not drop back down to 0.5"
    );
}

#[test]
fn a_new_gateway_with_idle_windows_keeps_start_value_and_does_not_warn() {
    let engine = standalone_engine();
    let said = logged(|| feed_each(engine, [0, 0], &load_reports(16, 0), Instant::now(), 17));
    assert_eq!(engine.found_share_for_test(), 1.0);
    assert!(
        !said.contains(" WARN "),
        "idle gateway must not warn: {said}"
    );
}

#[test]
fn an_idle_gateway_beside_busy_peers_caps_at_half_without_warning_and_recovers_on_light_solo_traffic(
) {
    let engine = standalone_engine();
    let said = logged(|| feed_each(engine, [0, 0], &load_reports(16, 0), Instant::now(), 41));
    assert_eq!(engine.found_share_for_test(), 0.5);
    assert!(
        !said.contains(" WARN "),
        "idle gateway must not warn: {said}"
    );

    let (start, mut share) = (Instant::now(), FoundShare::default());
    let mut last_idle = None;
    for s in 0..42 {
        if let Some(val) = share.read(0, 64, false, start + Duration::from_secs(s)) {
            last_idle = Some(val);
        }
    }
    assert_eq!(last_idle, Some(0.5));
    let mut recovered = None;
    for s in 42..48 {
        if let Some(val) = share.read(8, 8, false, start + Duration::from_secs(s)) {
            recovered = Some(val);
        }
    }
    assert_eq!(
        recovered,
        Some(1.0),
        "light solo window lifts 0.5 idle cap back to 1.0"
    );

    let (start, mut prior_low) = (Instant::now(), FoundShare::default());
    for s in 0..=5 {
        let _ = prior_low.read(16, 64, false, start + Duration::from_secs(s));
    }
    for s in 6..=47 {
        assert_eq!(
            prior_low.read(0, 64, false, start + Duration::from_secs(s)),
            None,
            "prior share <= 0.5 stays 0.25 across long idle"
        );
    }
}

#[test]
fn under_queued_servers_gateways_found_shares_sum_to_one() {
    let start = Instant::now();
    for (label, fleet) in [
        ("2 skewed", &[(18_usize, 18_usize), (6, 6)][..]),
        ("4 even", &[(6, 6), (6, 6), (6, 6), (6, 6)][..]),
    ] {
        let reports = load_reports(8, 16);
        let mut sum = 0.0;
        for &(a, b) in fleet {
            let engine = standalone_engine();
            feed_each(engine, [a, b], &reports, start, 5);
            sum += engine.found_share_for_test();
        }
        assert!(
            (sum - 1.0).abs() < 0.01,
            "{label}: shares over queued servers must sum to 1.0, got {sum}"
        );
    }
}

#[test]
fn a_report_without_waiting_falls_back_to_running_and_skips_excluded_ranks() {
    let omitted: SchedulerLoadSnapshot =
        serde_json::from_value(json!({ "dp_rank": 0, "num_running_reqs": 16 }))
            .expect("omitted waiting deserializes as 0");
    assert_eq!(omitted.num_waiting_reqs, 0);

    let excluded = SchedulerLoadSnapshot {
        dp_rank: 1,
        num_running_reqs: 100,
        num_waiting_reqs: 100,
        verdict_excluded: true,
        ..Default::default()
    };
    let make = |main: SchedulerLoadSnapshot, with_excluded: bool| -> HashMap<_, _> {
        (0..2)
            .map(|at| {
                let mut loads = vec![main.clone()];
                if with_excluded {
                    loads.push(excluded.clone());
                }
                (
                    url(at),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        loads,
                        ..Default::default()
                    },
                )
            })
            .collect()
    };

    let engine = standalone_engine();
    feed_each(
        engine,
        [8, 8],
        &make(omitted.clone(), false),
        Instant::now(),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.5);

    let mut negative = omitted;
    negative.num_waiting_reqs = -50;
    let engine = standalone_engine();
    feed_each(
        engine,
        [8, 8],
        &make(negative.clone(), true),
        Instant::now(),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.5);

    let mut only_excluded = make(negative, false);
    only_excluded.get_mut(&url(1)).expect("worker 1").loads[0].verdict_excluded = true;
    let engine = standalone_engine();
    feed_each(engine, [8, 8], &only_excluded, Instant::now(), 5);
    assert_eq!(
        engine.found_share_for_test(),
        0.5,
        "worker with 0 current ranks is skipped cleanly without inflating own"
    );
}

#[test]
fn a_gateway_under_60_percent_for_30_s_warns_once_and_re_arms_after_rising_above_60_percent() {
    let warned = said_over(&[(8, 32, 10)]);
    assert_eq!(warned.len(), 1, "warned once: {warned:?}");
    assert!(warned[0].contains("about 4 gateways"));
    assert!(warned[0].contains("--grand-central-address"));

    let rearmed = said_over(&[
        (8, 32, 7),
        (4, 8, 1),
        (16, 32, 1),
        (8, 32, 7),
        (24, 32, 1),
        (8, 32, 7),
    ]);
    assert_eq!(rearmed.len(), 2, "once each side of 60% rise: {rearmed:?}");

    let light_rearm = said_over(&[(8, 32, 7), (8, 8, 1), (8, 32, 7)]);
    assert_eq!(
        light_rearm.len(),
        2,
        "rising to 1.0 under 16 must re-arm warning: {light_rearm:?}"
    );
}

#[test]
fn a_copy_engine_under_finding_share_does_not_emit_a_duplicate_warning() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "live": { "pick": "round-robin" } },
        "bindings": [{
            "match": { "model": "*" },
            "labels": ["lane=live"],
            "profile": "live",
            "shadow": { "labels": ["lane=trial"], "percent": 100 }
        }]
    }))
    .expect("valid shadow spec");
    let copies = spec.for_copies().expect("shadow binding");
    let catalog = StageRegistry::builtin().holding_labels().finding_share();
    let applied = AppliedSpec::validate_in(&copies, &catalog, &[]).expect("copy spec validates");
    let engine = InProcess::new(applied);
    let said = logged(|| feed_each(&engine, [4, 4], &load_reports(16, 0), Instant::now(), 60));
    assert!(
        !said.contains(" WARN "),
        "copy engine must not emit a duplicate warning: {said}"
    );
}

#[test]
fn a_gateway_at_10s_and_15s_poll_cadences_with_jitter_and_late_polls_warns_and_caps_once() {
    for (cadence, ticks_ms) in [
        (
            "10s+jitter",
            &[0_u64, 10_002, 20_001, 30_003, 40_001, 50_002][..],
        ),
        (
            "10s+late-poll",
            &[0_u64, 10_000, 21_000, 31_000, 42_000, 52_000][..],
        ),
        ("15s+jitter", &[0_u64, 15_002, 30_001, 45_003, 60_002][..]),
    ] {
        let (start, mut share) = (Instant::now(), FoundShare::default());
        let mut updates = Vec::new();
        let said = logged(|| {
            for &ms in ticks_ms {
                if let Some(s) = share.read(16, 64, false, start + Duration::from_millis(ms)) {
                    updates.push((ms, s));
                }
            }
        });
        assert_eq!(
            updates.first(),
            Some(&(ticks_ms[1], 0.25)),
            "{cadence}: first update"
        );
        let warned: Vec<_> = said
            .lines()
            .filter(|line| line.contains(" WARN "))
            .collect();
        assert_eq!(warned.len(), 1, "{cadence}: must warn once: {warned:?}");
    }

    for (label, ticks_ms, expect_ms) in [
        (
            "10s+late-poll",
            &[0_u64, 10_000, 21_000, 31_000][..],
            31_000,
        ),
        ("15s+jitter", &[0_u64, 15_002, 30_001, 45_003][..], 45_003),
    ] {
        let (start, mut idle) = (Instant::now(), FoundShare::default());
        let mut caps = Vec::new();
        let said = logged(|| {
            for &ms in ticks_ms {
                if let Some(s) = idle.read(0, 64, false, start + Duration::from_millis(ms)) {
                    caps.push((ms, s));
                }
            }
        });
        assert_eq!(caps, vec![(expect_ms, 0.5)], "{label}: idle cap");
        assert!(!said.contains(" WARN "), "{label}: idle must not warn");
    }

    let (start, mut idle_stalled) = (Instant::now(), FoundShare::default());
    for s in [0_u64, 45, 50, 55] {
        assert_eq!(
            idle_stalled.read(0, 64, false, start + Duration::from_secs(s)),
            None,
            "initial 45 s stall must not cap at {s} s"
        );
    }

    let (start, mut hiccup) = (Instant::now(), FoundShare::default());
    let said = logged(|| {
        for s in (0_u64..=11).chain(14_u64..=43) {
            let _ = hiccup.read(16, 64, false, start + Duration::from_secs(s));
        }
    });
    assert_eq!(
        said.lines().filter(|l| l.contains(" WARN ")).count(),
        1,
        "3 s hiccup at 1 s cadence stays within WINDOW * 2 and warns once"
    );
}

#[test]
fn a_gateway_uses_local_at_sample_instead_of_current_load_after_completions() {
    let engine = standalone_engine();
    let reg = registry(2);
    let workers = reg.get_all();
    engine.set_registry(handed(&reg));
    let reports = load_reports(16, 0);
    let start = Instant::now();
    for second in 0..=5 {
        for worker in &workers {
            while worker.load() < 16 {
                worker.increment_load();
            }
        }
        publish_reports_with_workers(engine, &workers, &reports);
        for worker in &workers {
            while worker.load() > 1 {
                worker.decrement_load();
            }
        }
        engine.sweep(start + Duration::from_secs(second));
    }
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "32 local_at_sample against 32 reported keeps 1.0 even after completions"
    );
}

#[test]
fn a_failed_poll_with_no_current_ranks_does_not_close_a_window_or_shrink_share() {
    let engine = standalone_engine();
    let reg = registry(2);
    for worker in reg.get_all() {
        (0..4).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));
    let start = Instant::now();
    publish_reports(engine, &load_reports(16, 0));
    engine.sweep(start);
    publish_reports(engine, &HashMap::new());
    engine.sweep(start + Duration::from_secs(15));
    assert_eq!(engine.found_share_for_test(), 1.0);
}

#[tokio::test]
async fn a_failed_poll_retiring_one_worker_does_not_re_read_unchanged_peers() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicBool, Ordering},
    };

    use smg_worker::{
        identity::basic::ConnectionMode,
        load::monitor::poll_group_once_for_test,
        test_support::{ready_worker, LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{WorkerGroupKey, WorkerType},
    };

    let serve = |running: i32, fail: Arc<AtomicBool>, stop: Arc<AtomicBool>| {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test port");
        let addr = listener.local_addr().expect("local addr");
        listener.set_nonblocking(true).expect("nonblocking");
        let mut resp = one_rank_load(0, 0.0, 0.0);
        resp.loads[0].num_running_reqs = running;
        let body = serde_json::to_string(&resp).expect("serialize load");
        let thread = std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                        let mut buf = [0_u8; 512];
                        let _ = stream.read(&mut buf);
                        let reply = if fail.load(Ordering::Relaxed) {
                            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_owned()
                        } else {
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            )
                        };
                        let _ = stream.write_all(reply.as_bytes());
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{addr}"), thread)
    };

    let stop = Arc::new(AtomicBool::new(false));
    let fail_a = Arc::new(AtomicBool::new(false));
    let fail_b = Arc::new(AtomicBool::new(false));
    let (url_a, thread_a) = serve(4, Arc::clone(&fail_a), Arc::clone(&stop));
    let (url_b, thread_b) = serve(12, Arc::clone(&fail_b), Arc::clone(&stop));

    let reg = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker(&url_a, "model-a");
    (0..4).for_each(|_| worker_a.increment_load());
    let worker_b = ready_worker(&url_b, "model-b");
    reg.register(Arc::clone(&worker_a)).expect("register A");
    reg.register(Arc::clone(&worker_b)).expect("register B");

    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&reg),
        Arc::new(LoadReaders::Aware),
        10,
        false,
        false,
    ));
    let mut rx = monitor.subscribe();
    let group_a = WorkerGroupKey {
        model_id: "model-a".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let group_b = WorkerGroupKey {
        model_id: "model-b".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };

    let engine = standalone_engine();
    engine.set_registry(handed(&reg));
    let start = Instant::now();
    let interval = Duration::from_secs(10);
    for s in [0_u64, 5, 10] {
        let at = start + Duration::from_secs(s);
        poll_group_once_for_test(&monitor, &group_a, interval, at).await;
        poll_group_once_for_test(&monitor, &group_b, interval, at).await;
        take_load_receiver(engine, &mut rx);
        engine.sweep(at);
    }
    assert_eq!(engine.found_share_for_test(), 0.25);

    fail_b.store(true, Ordering::Relaxed);
    let at = start + Duration::from_secs(15);
    poll_group_once_for_test(&monitor, &group_b, interval, at).await;
    take_load_receiver(engine, &mut rx);
    engine.sweep(at);
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "B failing and retiring must not re-read unchanged A or inflate share to 0.4"
    );

    stop.store(true, Ordering::Relaxed);
    let _ = thread_a.join();
    let _ = thread_b.join();
}

#[test]
fn a_partial_or_placeholder_dp_report_never_inflates_share_or_drops_visible_peer_load() {
    let make_worker = |dp_rank_count: i32, ranks: &[(i32, i32, bool)]| WorkerLoadResponse {
        dp_rank_count,
        loads: ranks
            .iter()
            .map(
                |&(dp_rank, running, is_placeholder)| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: running,
                    is_placeholder,
                    ..Default::default()
                },
            )
            .collect(),
        ..Default::default()
    };

    let start = Instant::now();
    let engine = standalone_engine();
    let complete_both = HashMap::from([
        (
            url(0),
            make_worker(
                4,
                &[(0, 4, false), (1, 4, false), (2, 4, false), (3, 4, false)],
            ),
        ),
        (
            url(1),
            make_worker(
                4,
                &[(0, 4, false), (1, 4, false), (2, 4, false), (3, 4, false)],
            ),
        ),
    ]);
    feed_each(engine, [4, 4], &complete_both, start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let partial_both = HashMap::from([
        (url(0), make_worker(4, &[(0, 4, false)])),
        (url(1), make_worker(4, &[(0, 4, false)])),
    ]);
    feed_each(
        engine,
        [4, 4],
        &partial_both,
        start + Duration::from_secs(6),
        11,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "1-of-4 partial DP report must never inflate share to 1.0"
    );

    let placeholder_both = HashMap::from([
        (
            url(0),
            make_worker(
                4,
                &[(0, 4, false), (1, 0, true), (2, 0, true), (3, 0, true)],
            ),
        ),
        (
            url(1),
            make_worker(
                4,
                &[(0, 4, false), (1, 0, true), (2, 0, true), (3, 0, true)],
            ),
        ),
    ]);
    feed_each(
        engine,
        [4, 4],
        &placeholder_both,
        start + Duration::from_secs(18),
        11,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "placeholder DP ranks must never inflate share to 1.0"
    );

    // Mixed complete/partial fleet: A complete 16/16 + B partial 1-of-4 with 48 visible peer reqs.
    let mixed = standalone_engine();
    let complete_a_b = HashMap::from([
        (url(0), make_worker(1, &[(0, 16, false)])),
        (
            url(1),
            make_worker(
                4,
                &[
                    (0, 12, false),
                    (1, 12, false),
                    (2, 12, false),
                    (3, 12, false),
                ],
            ),
        ),
    ]);
    feed_each(mixed, [16, 0], &complete_a_b, start, 5);
    assert_eq!(mixed.found_share_for_test(), 0.25);

    let a_complete_b_partial_48 = HashMap::from([
        (url(0), make_worker(1, &[(0, 16, false)])),
        (url(1), make_worker(4, &[(0, 48, false)])),
    ]);
    feed_each(
        mixed,
        [16, 0],
        &a_complete_b_partial_48,
        start + Duration::from_secs(6),
        11,
    );
    assert_eq!(
        mixed.found_share_for_test(),
        0.25,
        "mixed fleet must keep visible 48 peer requests on partial B instead of restoring 1.0"
    );

    let a_complete_b_partial_16 = HashMap::from([
        (url(0), make_worker(1, &[(0, 16, false)])),
        (url(1), make_worker(4, &[(0, 16, false)])),
    ]);
    feed_each(
        mixed,
        [16, 0],
        &a_complete_b_partial_16,
        start + Duration::from_secs(18),
        11,
    );
    assert_eq!(
        mixed.found_share_for_test(),
        0.25,
        "partial B with fewer visible ranks must still block upward inflation above 0.25"
    );

    // Starting fresh at 1.0 with A complete 16/16 + B partial 0/48 must still drop down to 0.25.
    let fresh_mixed = standalone_engine();
    feed_each(fresh_mixed, [16, 0], &a_complete_b_partial_48, start, 5);
    assert_eq!(
        fresh_mixed.found_share_for_test(),
        0.25,
        "visible busy rank on partial B proves true share <= 0.25 even from 1.0"
    );
}

#[test]
fn sustained_polling_slowdown_adopts_slower_cadence_for_idle_and_warning() {
    let cases: [(&str, Vec<u64>); 3] = [
        ("5s->15s", vec![0, 5, 20, 35, 50, 65, 80, 95, 110]),
        (
            "1s->15s",
            (0..=19).chain((1..=8).map(|k| 19 + 15 * k)).collect(),
        ),
        (
            "1s->20s",
            (0..=19).chain((1..=8).map(|k| 19 + 20 * k)).collect(),
        ),
    ];
    for (label, ticks) in cases {
        let (start, mut idle) = (Instant::now(), FoundShare::default());
        let capped = ticks
            .iter()
            .any(|&s| idle.read(0, 64, false, start + Duration::from_secs(s)) == Some(0.5));
        assert!(capped, "{label}: sustained slowdown must cap idle");

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in &ticks {
                let _ = low.read(16, 64, false, start + Duration::from_secs(s));
            }
        });
        assert_eq!(
            said.lines().filter(|l| l.contains(" WARN ")).count(),
            1,
            "{label}: sustained slowdown must warn once: {said}"
        );
    }

    // Slowdown to 15 s, then back to 1 s, then a 30 s stall must still be caught as a stall.
    let (start, mut share) = (Instant::now(), FoundShare::default());
    for s in 0..=5 {
        let _ = share.read(64, 64, false, start + Duration::from_secs(s));
    }
    for s in [20_u64, 35, 50, 65] {
        let _ = share.read(64, 64, false, start + Duration::from_secs(s));
    }
    for s in 66..=77 {
        let _ = share.read(64, 64, false, start + Duration::from_secs(s));
    }
    for s in [79_u64, 109, 110, 111, 112, 113, 114, 115] {
        assert_eq!(
            share.read(0, 64, false, start + Duration::from_secs(s)),
            None,
            "after speeding back up to 1 s, a 30 s stall must not cap at {s} s"
        );
    }
}

#[test]
fn steady_staggered_polling_reaches_idle_cap_and_warning() {
    let staggered_alt: Vec<u64> = (0..4)
        .flat_map(|k| [0, 4, 11, 13, 18].into_iter().map(move |d| 20 * k + d))
        .collect();
    let staggered_30_4g: Vec<u64> = (0..4)
        .flat_map(|k| [0, 6, 9, 15].into_iter().map(move |d| 30 * k + d))
        .collect();
    let staggered_20_4g: Vec<u64> = (0..4)
        .flat_map(|k| [0, 1, 6, 7].into_iter().map(move |d| 20 * k + d))
        .collect();
    let staggered_30_3g: Vec<u64> = (0..4)
        .flat_map(|k| [0, 5, 10].into_iter().map(move |d| 30 * k + d))
        .collect();
    let staggered_25_3g: Vec<u64> = (0..4)
        .flat_map(|k| [0, 5, 10].into_iter().map(move |d| 25 * k + d))
        .collect();
    let staggered_30_4g_5s: Vec<u64> = (0..4)
        .flat_map(|k| [0, 5, 10, 15].into_iter().map(move |d| 30 * k + d))
        .collect();
    let cases: [(&str, Vec<u64>); 8] = [
        ("alternating-11s-5s", staggered_alt),
        ("3-group-20s", vec![0, 4, 8, 20, 24, 28, 40, 44, 48]),
        ("2-group-20s", vec![0, 5, 20, 25, 40, 45, 60, 65, 80, 85]),
        ("4-group-30s-0-6-9-15", staggered_30_4g),
        ("4-group-20s-0-1-6-7", staggered_20_4g),
        ("3-group-30s-0-5-10", staggered_30_3g),
        ("3-group-25s-0-5-10", staggered_25_3g),
        ("4-group-30s-0-5-10-15", staggered_30_4g_5s),
    ];
    for (label, ticks) in cases {
        let (start, mut idle) = (Instant::now(), FoundShare::default());
        let capped = ticks
            .iter()
            .any(|&s| idle.read(0, 64, false, start + Duration::from_secs(s)) == Some(0.5));
        assert!(capped, "{label}: staggered polling must reach idle cap");

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in &ticks {
                let _ = low.read(16, 64, false, start + Duration::from_secs(s));
            }
        });
        assert_eq!(
            said.lines().filter(|l| l.contains(" WARN ")).count(),
            1,
            "{label}: staggered polling must warn once: {said}"
        );
    }
}

#[test]
fn a_reporting_stall_inside_or_between_windows_resets_idle_and_warning_timers() {
    for (kind, ticks) in [
        ("inside", [0_u64, 5, 10, 70]),
        ("between", [0_u64, 5, 65, 70]),
        ("pause-10s", [0_u64, 10, 70, 80]),
    ] {
        let (start, mut idle) = (Instant::now(), FoundShare::default());
        for s in ticks {
            assert_eq!(
                idle.read(0, 64, false, start + Duration::from_secs(s)),
                None,
                "{kind}: 60 s stall must not cap at {s} s"
            );
        }
        let last = ticks[3];
        for d in [5_u64, 10] {
            assert_eq!(
                idle.read(0, 64, false, start + Duration::from_secs(last + d)),
                None,
                "{kind}: stall duration must not count toward post-stall 30 s timer"
            );
        }
        assert!(
            [15_u64, 20, 25, 30, 35, 40].into_iter().any(|d| idle.read(
                0,
                64,
                false,
                start + Duration::from_secs(last + d)
            ) == Some(0.5)),
            "{kind}: healthy post-stall reads must still cap after 30 s"
        );

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for s in ticks.into_iter().chain([last + 5, last + 10]) {
                let _ = low.read(16, 64, false, start + Duration::from_secs(s));
            }
        });
        assert!(
            !said.contains(" WARN "),
            "{kind}: stall must not warn: {said}"
        );
    }

    for (label, ticks) in [
        (
            "back-to-back-inside",
            &[0_u64, 5, 10, 70, 75, 135, 140, 200][..],
        ),
        ("back-to-back-between", &[0_u64, 5, 65, 70, 75, 135][..]),
        (
            "startup-then-second-outage",
            &[0, 1, 2, 3, 4, 64, 65, 66, 67, 68, 69, 129][..],
        ),
        (
            "flapping-1s",
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 72, 73, 190, 191, 400,
            ][..],
        ),
        ("cold-first-stall", &[0, 30, 31, 32, 33, 34, 35, 36][..]),
    ] {
        let (start, mut idle) = (Instant::now(), FoundShare::default());
        for &s in ticks {
            assert_eq!(
                idle.read(0, 64, false, start + Duration::from_secs(s)),
                None,
                "{label}: stall sequence must not cap at {s} s"
            );
        }
        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in ticks {
                let _ = low.read(16, 64, false, start + Duration::from_secs(s));
            }
        });
        assert!(
            !said.contains(" WARN "),
            "{label}: stall sequence must not warn"
        );
    }

    let (start, mut post_busy) = (Instant::now(), FoundShare::default());
    for s in 0..=5 {
        let _ = post_busy.read(64, 64, false, start + Duration::from_secs(s));
    }
    for s in [10_u64, 40, 41, 42, 43, 44, 45, 46] {
        assert_eq!(
            post_busy.read(0, 64, false, start + Duration::from_secs(s)),
            None,
            "30 s stall starting a fresh idle run after 1 s cadence must not cap at {s} s"
        );
    }

    // Pin the documented 25 s consecutive-gap limit for single-group steady polling.
    let (start, mut at_limit) = (Instant::now(), FoundShare::default());
    let capped_25 = (0_u64..=4)
        .any(|k| at_limit.read(0, 64, false, start + Duration::from_secs(25 * k)) == Some(0.5));
    assert!(capped_25, "steady 25 s single-group cadence must still cap");

    let (start, mut over_limit_idle, mut over_limit_low) =
        (Instant::now(), FoundShare::default(), FoundShare::default());
    let said = logged(|| {
        for k in 0_u64..=6 {
            let at = start + Duration::from_secs(30 * k);
            assert_eq!(
                over_limit_idle.read(0, 64, false, at),
                None,
                "steady 30 s single-group cadence exceeds 25 s gap limit and must not cap"
            );
            let _ = over_limit_low.read(16, 64, false, at);
        }
    });
    assert!(
        !said.contains(" WARN "),
        "steady 30 s single-group cadence exceeds 25 s gap limit and must not warn: {said}"
    );
}

#[test]
fn finding_share_declares_host_load_feed_need_without_request_path_reads_loads() {
    let finding = StageRegistry::builtin().finding_share();

    let plain_rr: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("valid round-robin spec");
    let plain_applied = AppliedSpec::validate_in(&plain_rr, &finding, &[]).expect("valid");
    assert!(
        !plain_applied.needs().loads,
        "admission-free round-robin spec must not force host load polling"
    );
    assert!(
        plain_applied.engine().finds_share,
        "estimator still runs for shared-worker warnings whenever loads are polled"
    );
    assert!(
        !InProcess::new(plain_applied).enforces_found_share(),
        "admission-free spec does not enforce found share"
    );

    let numbered: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "a": { "share": 0.5, "rate_limits": [{ "by": "admission", "requests_per_minute": 16, "mode": "enforce" }] } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "a" }]
    }))
    .expect("valid numbered spec");
    let numbered_applied = AppliedSpec::validate_in(&numbered, &finding, &[]).expect("valid");
    assert!(
        !numbered_applied.needs().loads,
        "explicit numeric share must not force host load polling"
    );
    assert!(numbered_applied.engine().finds_share);
    assert!(
        !InProcess::new(numbered_applied).enforces_found_share(),
        "numeric share does not enforce found share even while host runs estimator"
    );

    let auto_rl: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "a": { "rate_limits": [{ "by": "admission", "requests_per_minute": 16, "mode": "enforce" }] } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "a" }]
    }))
    .expect("valid auto rate-limit spec");
    let applied = AppliedSpec::validate_in(&auto_rl, &finding, &[]).expect("valid");
    assert!(
        applied.needs().loads,
        "bound share: auto admission under finding_share() must declare host load-feed demand"
    );
    let engine = InProcess::new(applied);
    assert!(engine.enforces_found_share());
    assert!(
        !engine.in_force().reads_loads,
        "round-robin with finding_share() must not turn on per-request reads_loads"
    );

    let plain = StageRegistry::builtin();
    let without_finding = AppliedSpec::validate_in(&auto_rl, &plain, &[]).expect("valid");
    assert!(!without_finding.needs().loads);
}

#[expect(
    clippy::await_holding_lock,
    reason = "holds FanOutState mutex across paused-clock advance to force drop A to stall before locking"
)]
#[tokio::test(start_paused = true)]
async fn concurrent_fan_out_guard_drop_reads_closing_instant_under_mutex() {
    use std::{collections::HashMap, sync::mpsc};

    use tokio::runtime::Handle;

    use crate::engine::in_process::{
        membership::tests::{handed, registry},
        task::tests::{publish_reports, url},
    };

    let finding = StageRegistry::builtin().finding_share();
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "a": { "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] } } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "a" }]
    }))
    .expect("valid spec");
    let applied = AppliedSpec::validate_in(&spec, &finding, &[]).expect("valid");
    let engine = InProcess::new(applied);
    let reg = registry(2);
    let workers = reg.get_all();
    (0..4).for_each(|_| workers[0].increment_load());
    engine.set_registry(handed(&reg));

    let guard_a = engine.hold_fan_out();
    let guard_b = engine.hold_fan_out();
    tokio::time::advance(Duration::from_secs(1)).await;

    let state = Arc::clone(engine.found_fan_out.get().expect("fan out state"));
    let mut lock = state.0.lock();
    let handle = Handle::current();
    let (entered_tx, entered_rx) = mpsc::channel();
    let drop_a = std::thread::spawn(move || {
        let _rt = handle.enter();
        entered_tx.send(()).unwrap();
        drop(guard_a);
    });
    entered_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(50));

    tokio::time::advance(Duration::from_secs(2)).await;
    let during_b = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(2)).await;
    let b_ended = tokio::time::Instant::now().into_std();

    lock.active = lock.active.saturating_sub(1);
    lock.seq = lock.seq.wrapping_add(1);
    std::mem::forget(guard_b);
    drop(lock);
    drop_a.join().unwrap();

    assert!(
        state.0.lock().closed.last().expect("closed interval").1 >= b_ended,
        "closing timestamp must be captured under the mutex after B finishes"
    );

    for _ in 0..=12 {
        tokio::time::advance(Duration::from_secs(1)).await;
        let fresh = tokio::time::Instant::now().into_std();
        let mut reports = HashMap::new();
        let mut w0 = one_rank_load(0, 0.0, 0.0);
        w0.loads[0].num_running_reqs = 16;
        w0.loads[0].sampled_at = Some(during_b);
        w0.sampled_at = Some(during_b);
        reports.insert(url(0), w0);

        let mut w1 = one_rank_load(0, 0.0, 0.0);
        w1.loads[0].num_running_reqs = 0;
        w1.loads[0].sampled_at = Some(fresh);
        w1.sampled_at = Some(fresh);
        reports.insert(url(1), w1);

        publish_reports(&engine, &reports);
        engine.sweep(fresh);
    }
    assert!(
        (engine.found_share_for_test() - 1.0).abs() < f64::EPSILON,
        "sample taken while guard B was still active must not lower share; got {}",
        engine.found_share_for_test()
    );
}

#[test]
fn a_placeholder_only_worker_marks_the_window_partial_and_blocks_inflation() {
    let make_worker = |dp_rank_count: i32, ranks: &[(i32, i32, bool)]| WorkerLoadResponse {
        dp_rank_count,
        loads: ranks
            .iter()
            .map(
                |&(dp_rank, running, is_placeholder)| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: running,
                    is_placeholder,
                    ..Default::default()
                },
            )
            .collect(),
        ..Default::default()
    };

    let start = Instant::now();
    let engine = standalone_engine();
    let complete = HashMap::from([
        (url(0), make_worker(1, &[(0, 16, false)])),
        (
            url(1),
            make_worker(
                4,
                &[
                    (0, 12, false),
                    (1, 12, false),
                    (2, 12, false),
                    (3, 12, false),
                ],
            ),
        ),
    ]);
    feed_each(engine, [16, 0], &complete, start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let b_placeholder_only = HashMap::from([
        (url(0), make_worker(1, &[(0, 16, false)])),
        (
            url(1),
            make_worker(4, &[(0, 0, true), (1, 0, true), (2, 0, true), (3, 0, true)]),
        ),
    ]);
    feed_each(
        engine,
        [16, 0],
        &b_placeholder_only,
        start + Duration::from_secs(6),
        11,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "placeholder-only worker B must mark window partial so refreshing A does not inflate to 1.0"
    );
}

#[test]
fn partial_windows_above_60_percent_clear_low_without_warning_or_rearming() {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let said = logged(|| {
        assert_eq!(share.read(8, 32, false, start), None);
        assert_eq!(
            share.read(8, 32, false, start + Duration::from_secs(5)),
            Some(0.25)
        );
        for s in (10_u64..=45).step_by(5) {
            assert_eq!(
                share.read(16, 16, true, start + Duration::from_secs(s)),
                None
            );
        }
    });
    assert!(
        !said.contains(" WARN "),
        "partial 16/16 windows must clear low timer and not falsely warn: {said}"
    );
    assert_eq!(share.last, Some(0.25));

    // Once warned, partial >= 0.6 windows must not re-arm the warning on incomplete evidence.
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let said = logged(|| {
        for s in 0..=41 {
            let _ = share.read(8, 32, false, start + Duration::from_secs(s));
        }
        for s in 42..=53 {
            let _ = share.read(64, 64, true, start + Duration::from_secs(s));
        }
        for s in 54..=95 {
            let _ = share.read(8, 32, false, start + Duration::from_secs(s));
        }
    });
    assert_eq!(
        said.lines().filter(|l| l.contains(" WARN ")).count(),
        1,
        "partial >= 0.6 window must not re-arm warning: {said}"
    );
}

#[test]
fn overflow_safe_accumulation_and_zero_load_reports() {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let huge = u64::MAX / 2 + 1;
    assert_eq!(share.read(huge, huge, false, start), None);
    assert_eq!(
        share.read(huge, huge, false, start + Duration::from_secs(5)),
        Some(1.0)
    );

    let (start, mut zero) = (Instant::now(), FoundShare::default());
    for s in 0..=11 {
        let _ = zero.read(0, 0, false, start + Duration::from_secs(s));
    }
    assert_eq!(
        zero.read(0, 64, false, start + Duration::from_secs(12)),
        None
    );
}
