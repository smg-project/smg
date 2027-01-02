use std::{
    collections::HashMap,
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    identity::basic::Worker,
    load::state::one_rank_load,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus},
};

use super::FoundShare;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::ShedReason,
        framework::admission::edges::tests::logged,
        in_process::{
            lists::PublishedList,
            membership::tests::{handed, registry},
            task::tests::{
                publish_reports, publish_reports_with_workers, take_load_receiver, url, MODEL,
            },
            InProcess, WorkerLists,
        },
        view::fingerprint,
        DecisionEngine, PlaceRequest, Prompt, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::lease::{ReleaseReason, Side},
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

fn window_end(own: u64, reported: u64, bound: bool) -> Option<f64> {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let mut last = None;
    for second in 0..=5 {
        last = share.read(
            own,
            reported,
            false,
            bound,
            start + Duration::from_secs(second),
        );
    }
    last
}

fn said_over(phases: &[(u64, u64, u64, bool)]) -> Vec<String> {
    let (start, mut share, mut second) = (Instant::now(), FoundShare::default(), 0_u64);
    let said = logged(|| {
        for &(own, reported, windows, bound) in phases {
            for _ in 0..windows {
                for _ in 0..6 {
                    let _ = share.read(
                        own,
                        reported,
                        false,
                        bound,
                        start + Duration::from_secs(second),
                    );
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
    assert_eq!(share.read(16, 64, false, false, start), None);
    assert_eq!(
        share.read(16, 64, false, false, start + Duration::from_secs(4)),
        None
    );
    assert_eq!(
        share.read(16, 64, false, false, start + Duration::from_secs(5)),
        Some(0.25)
    );
}

#[test]
fn a_found_share_clamps_to_a_64th_floor_and_whole_ceiling() {
    assert_eq!(window_end(1, 1000, false), Some(1.0 / 64.0));
    assert_eq!(window_end(100, 32, false), Some(1.0));
}

#[test]
fn a_found_share_stays_put_under_16_at_startup_and_recovers_upward_when_peers_leave() {
    assert_eq!(window_end(1, 15, false), None);
    assert_eq!(window_end(2, 10, true), None);

    let (start, mut share) = (Instant::now(), FoundShare::default());
    let mut run_window = |from: u64, own: u64, rep: u64, partial: bool, bound: bool| {
        let mut out = None;
        for d in 0..=5 {
            if let Some(s) = share.read(
                own,
                rep,
                partial,
                bound,
                start + Duration::from_secs(from + d),
            ) {
                out = Some(s);
            }
        }
        out
    };
    assert_eq!(run_window(0, 8, 128, false, false), Some(1.0 / 16.0));
    assert_eq!(
        run_window(6, 8, 8, false, false),
        None,
        "quiet lull under 16 with no binding limit keeps 1/16"
    );
    assert_eq!(
        run_window(12, 8, 8, true, true),
        None,
        "partial window under 16 still blocks inflation even when binding"
    );
    assert_eq!(
        run_window(18, 8, 8, false, true),
        Some(1.0),
        "after 15 peers leave and a limit binds, own == reported == 8 < 16 recovers to 1.0"
    );
    assert_eq!(
        run_window(24, 4, 8, false, true),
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
        if let Some(val) = share.read(0, 64, false, false, start + Duration::from_secs(s)) {
            last_idle = Some(val);
        }
    }
    assert_eq!(last_idle, Some(0.5));
    let mut quiet = None;
    for s in 42..48 {
        if let Some(val) = share.read(8, 8, false, false, start + Duration::from_secs(s)) {
            quiet = Some(val);
        }
    }
    assert_eq!(quiet, None, "light quiet window without binding keeps 0.5");
    let mut recovered = None;
    for s in 48..54 {
        if let Some(val) = share.read(8, 8, false, true, start + Duration::from_secs(s)) {
            recovered = Some(val);
        }
    }
    assert_eq!(
        recovered,
        Some(1.0),
        "binding light solo window lifts 0.5 idle cap back to 1.0"
    );

    let (start, mut prior_low) = (Instant::now(), FoundShare::default());
    for s in 0..=5 {
        let _ = prior_low.read(16, 64, false, false, start + Duration::from_secs(s));
    }
    for s in 6..=47 {
        assert_eq!(
            prior_low.read(0, 64, false, false, start + Duration::from_secs(s)),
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
    let warned = said_over(&[(8, 32, 10, false)]);
    assert_eq!(warned.len(), 1, "warned once: {warned:?}");
    assert!(warned[0].contains("about 4 gateways"));
    assert!(warned[0].contains("--grand-central-address"));

    let rearmed = said_over(&[
        (8, 32, 7, false),
        (4, 8, 1, false),
        (16, 32, 1, false),
        (8, 32, 7, false),
        (24, 32, 1, false),
        (8, 32, 7, false),
    ]);
    assert_eq!(rearmed.len(), 2, "once each side of 60% rise: {rearmed:?}");

    let quiet_lull = said_over(&[(8, 32, 7, false), (8, 8, 1, false), (8, 32, 7, false)]);
    assert_eq!(
        quiet_lull.len(),
        1,
        "quiet lull under 16 must not lift share or re-arm warning: {quiet_lull:?}"
    );

    let light_rearm = said_over(&[(8, 32, 7, false), (8, 8, 1, true), (8, 32, 7, false)]);
    assert_eq!(
        light_rearm.len(),
        2,
        "binding rise to 1.0 under 16 must re-arm warning: {light_rearm:?}"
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
                if let Some(s) = share.read(16, 64, false, false, start + Duration::from_millis(ms))
                {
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
                if let Some(s) = idle.read(0, 64, false, false, start + Duration::from_millis(ms)) {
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
            idle_stalled.read(0, 64, false, false, start + Duration::from_secs(s)),
            None,
            "initial 45 s stall must not cap at {s} s"
        );
    }

    let (start, mut hiccup) = (Instant::now(), FoundShare::default());
    let said = logged(|| {
        for s in (0_u64..=11).chain(14_u64..=43) {
            let _ = hiccup.read(16, 64, false, false, start + Duration::from_secs(s));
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
            .any(|&s| idle.read(0, 64, false, false, start + Duration::from_secs(s)) == Some(0.5));
        assert!(capped, "{label}: sustained slowdown must cap idle");

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in &ticks {
                let _ = low.read(16, 64, false, false, start + Duration::from_secs(s));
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
        let _ = share.read(64, 64, false, false, start + Duration::from_secs(s));
    }
    for s in [20_u64, 35, 50, 65] {
        let _ = share.read(64, 64, false, false, start + Duration::from_secs(s));
    }
    for s in 66..=77 {
        let _ = share.read(64, 64, false, false, start + Duration::from_secs(s));
    }
    for s in [79_u64, 109, 110, 111, 112, 113, 114, 115] {
        assert_eq!(
            share.read(0, 64, false, false, start + Duration::from_secs(s)),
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
            .any(|&s| idle.read(0, 64, false, false, start + Duration::from_secs(s)) == Some(0.5));
        assert!(capped, "{label}: staggered polling must reach idle cap");

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in &ticks {
                let _ = low.read(16, 64, false, false, start + Duration::from_secs(s));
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
                idle.read(0, 64, false, false, start + Duration::from_secs(s)),
                None,
                "{kind}: 60 s stall must not cap at {s} s"
            );
        }
        let last = ticks[3];
        for d in [5_u64, 10] {
            assert_eq!(
                idle.read(0, 64, false, false, start + Duration::from_secs(last + d)),
                None,
                "{kind}: stall duration must not count toward post-stall 30 s timer"
            );
        }
        assert!(
            [15_u64, 20, 25, 30, 35, 40].into_iter().any(|d| idle.read(
                0,
                64,
                false,
                false,
                start + Duration::from_secs(last + d)
            ) == Some(0.5)),
            "{kind}: healthy post-stall reads must still cap after 30 s"
        );

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for s in ticks.into_iter().chain([last + 5, last + 10]) {
                let _ = low.read(16, 64, false, false, start + Duration::from_secs(s));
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
                idle.read(0, 64, false, false, start + Duration::from_secs(s)),
                None,
                "{label}: stall sequence must not cap at {s} s"
            );
        }
        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for &s in ticks {
                let _ = low.read(16, 64, false, false, start + Duration::from_secs(s));
            }
        });
        assert!(
            !said.contains(" WARN "),
            "{label}: stall sequence must not warn"
        );
    }

    let (start, mut post_busy) = (Instant::now(), FoundShare::default());
    for s in 0..=5 {
        let _ = post_busy.read(64, 64, false, false, start + Duration::from_secs(s));
    }
    for s in [10_u64, 40, 41, 42, 43, 44, 45, 46] {
        assert_eq!(
            post_busy.read(0, 64, false, false, start + Duration::from_secs(s)),
            None,
            "30 s stall starting a fresh idle run after 1 s cadence must not cap at {s} s"
        );
    }

    // Pin the documented 25 s consecutive-gap limit for single-group steady polling.
    let (start, mut at_limit) = (Instant::now(), FoundShare::default());
    let capped_25 = (0_u64..=4).any(|k| {
        at_limit.read(0, 64, false, false, start + Duration::from_secs(25 * k)) == Some(0.5)
    });
    assert!(capped_25, "steady 25 s single-group cadence must still cap");

    let (start, mut over_limit_idle, mut over_limit_low) =
        (Instant::now(), FoundShare::default(), FoundShare::default());
    let said = logged(|| {
        for k in 0_u64..=6 {
            let at = start + Duration::from_secs(30 * k);
            assert_eq!(
                over_limit_idle.read(0, 64, false, false, at),
                None,
                "steady 30 s single-group cadence exceeds 25 s gap limit and must not cap"
            );
            let _ = over_limit_low.read(16, 64, false, false, at);
        }
    });
    assert!(
        !said.contains(" WARN "),
        "steady 30 s single-group cadence exceeds 25 s gap limit and must not warn: {said}"
    );
}

#[test]
fn finding_share_declares_host_load_feed_need_without_request_path_reads_loads() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("valid round-robin spec");
    let finding = StageRegistry::builtin().finding_share();
    let applied = AppliedSpec::validate_in(&spec, &finding, &[]).expect("valid");
    assert!(
        applied.needs().loads,
        "finding_share() must declare host load-feed demand even on round-robin"
    );
    let engine = InProcess::new(applied);
    assert!(
        !engine.in_force().reads_loads,
        "round-robin with finding_share() must not turn on per-request reads_loads"
    );

    let plain = StageRegistry::builtin();
    let plain_applied = AppliedSpec::validate_in(&spec, &plain, &[]).expect("valid");
    assert!(!plain_applied.needs().loads);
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
        assert_eq!(share.read(8, 32, false, false, start), None);
        assert_eq!(
            share.read(8, 32, false, false, start + Duration::from_secs(5)),
            Some(0.25)
        );
        for s in (10_u64..=45).step_by(5) {
            assert_eq!(
                share.read(16, 16, true, false, start + Duration::from_secs(s)),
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
            let _ = share.read(8, 32, false, false, start + Duration::from_secs(s));
        }
        for s in 42..=53 {
            let _ = share.read(64, 64, true, false, start + Duration::from_secs(s));
        }
        for s in 54..=95 {
            let _ = share.read(8, 32, false, false, start + Duration::from_secs(s));
        }
    });
    assert_eq!(
        said.lines().filter(|l| l.contains(" WARN ")).count(),
        1,
        "partial >= 0.6 window must not re-arm warning: {said}"
    );
}

fn admitting_spec(generation: u64, admissions: Value, bindings: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": admissions,
        "bindings": bindings,
    }))
    .expect("valid admitting spec")
}

fn admitting_engine(
    spec: PolicySpec,
    catalog: &StageRegistry,
) -> (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList) {
    let reg = registry(2);
    let mut workers = reg.get_all();
    workers.sort_by(|a, b| a.url().cmp(b.url()));
    let workers: Arc<[Arc<dyn Worker>]> = workers.into();
    let applied = AppliedSpec::validate_in(&spec, catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    engine.set_registry(handed(&reg));
    let members = PublishedList::new(Arc::clone(&workers));
    (engine, workers, members)
}

fn feed_window(
    engine: &InProcess,
    workers: &[Arc<dyn Worker>],
    own: [usize; 2],
    reports: &HashMap<String, WorkerLoadResponse>,
    start: Instant,
    seconds: u64,
) {
    for (worker, target) in workers.iter().zip(own) {
        while worker.load() < target {
            worker.increment_load();
        }
        while worker.load() > target {
            worker.decrement_load();
        }
    }
    for second in 0..=seconds {
        publish_reports_with_workers(engine, workers, reports);
        engine.sweep(start + Duration::from_secs(second));
    }
}

fn place_req<'a>(members: &'a PublishedList, model: &'a str, priority: i32) -> PlaceRequest<'a> {
    PlaceRequest {
        priority,
        ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
    }
}

#[test]
fn a_quiet_lull_without_binding_limits_preserves_settled_share_on_in_process() {
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 100, "mode": "enforce" }],
                "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let (engine, workers, _members) = admitting_engine(spec, &catalog);
    let start = Instant::now();

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "quiet under-16 lull with no binding limit must keep settled 0.25 share"
    );
}

#[test]
fn a_binding_following_rate_limit_lifts_found_share_under_16() {
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().finding_share();
    let (engine, workers, members) = admitting_engine(spec, &catalog);
    let start = Instant::now();

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "quiet lull before rate-limit refusal keeps 0.25"
    );

    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    assert!(engine.place(&req).is_ok());
    assert!(matches!(engine.place(&req), Err(Unplaced::Shed { .. })));

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "enforced following rate-limit refusal lifts under-16 share to 1.0"
    );

    feed_window(
        engine,
        &workers,
        [4, 4],
        &load_reports(16, 0),
        start + Duration::from_secs(18),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(24),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "earlier refusal does not leak into a later quiet window"
    );

    let tenant_spec = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "tenant", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let tenant_cat = StageRegistry::builtin().stating_tenants().finding_share();
    let (engine, workers, members) = admitting_engine(tenant_spec, &tenant_cat);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let tenant_req = PlaceRequest {
        tenant: Some("acme"),
        tenant_hash: fingerprint(b"acme"),
        ..place_req(&members, MODEL, 0)
    };
    assert!(engine.place(&tenant_req).is_ok());
    assert!(engine.place(&tenant_req).is_ok());
    assert!(matches!(
        engine.place(&tenant_req),
        Err(Unplaced::Shed { .. })
    ));

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "tenant-scoped enforced rate-limit refusal lifts under-16 share to 1.0"
    );
}

#[test]
fn a_binding_following_load_limit_hold_or_ceiling_lifts_found_share_under_16() {
    let start = Instant::now();
    let scheduled = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let (engine, workers, members) = admitting_engine(scheduled, &catalog);

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    let req = place_req(&members, MODEL, -100);
    let mut held_live = Vec::new();
    for _ in 0..4 {
        let mut placed = engine.place(&req).expect("within 2x2 ceiling");
        placed.sent(Side::Single);
        held_live.push(placed);
    }
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("5th request must hold past 2x2 load limit");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);
    drop(held_live);

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "scheduled following load-limit hold lifts under-16 share to 1.0"
    );

    let unscheduled = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().finding_share();
    let (engine, workers, members) = admitting_engine(unscheduled, &catalog);

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    // Hit ceiling on one worker transiently and release before the next load poll.
    let req = place_req(&members, MODEL, 0);
    let mut transient = Vec::new();
    for _ in 0..3 {
        let mut placed = engine.place(&req).expect("unscheduled places");
        placed.sent(Side::Single);
        transient.push(placed);
    }
    drop(transient);

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "transient unscheduled load-limit ceiling hit lifts under-16 share to 1.0"
    );
}

#[test]
fn a_sustained_load_limit_ceiling_lifts_a_later_complete_under_16_window() {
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
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin()
        .counting_worker_load()
        .finding_share();
    let (engine, workers, members) = admitting_engine(spec, &catalog);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    let start = Instant::now();

    let busy = HashMap::from([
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
    feed_window(engine, &workers, [1, 1], &busy, start, 5);
    assert_eq!(engine.found_share_for_test(), 1.0 / 16.0);

    let quiet_light = HashMap::from([
        (
            url(0),
            make_worker(
                4,
                &[(0, 1, false), (1, 0, false), (2, 0, false), (3, 0, false)],
            ),
        ),
        (
            url(1),
            make_worker(
                4,
                &[(0, 1, false), (1, 0, false), (2, 0, false), (3, 0, false)],
            ),
        ),
    ]);
    feed_window(
        engine,
        &workers,
        [1, 1],
        &quiet_light,
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0 / 16.0,
        "quiet complete under-16 window below ceiling keeps 1/16"
    );

    // Partial DP window hits and consumes the 0->1 ceiling edge while blocking upward inflation.
    let partial_light = HashMap::from([
        (url(0), make_worker(4, &[(0, 2, false)])),
        (url(1), make_worker(4, &[(0, 2, false)])),
    ]);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &partial_light,
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0 / 16.0,
        "partial DP window blocks inflation even while limit is binding"
    );

    // Next complete under-16 window has no new edge; live over-ceiling state still lifts share.
    let complete_light = HashMap::from([
        (
            url(0),
            make_worker(
                4,
                &[(0, 1, false), (1, 1, false), (2, 0, false), (3, 0, false)],
            ),
        ),
        (
            url(1),
            make_worker(
                4,
                &[(0, 1, false), (1, 1, false), (2, 0, false), (3, 0, false)],
            ),
        ),
    ]);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &complete_light,
        start + Duration::from_secs(18),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "sustained ceiling across windows lifts the next complete under-16 window"
    );
}

#[test]
fn non_following_count_only_report_only_and_not_ready_limits_do_not_lift_share_under_16() {
    let start = Instant::now();
    let catalog = StageRegistry::builtin().holding_requests().finding_share();

    // 1. Fixed share: 0.5 enforced rate limit beside an idle share: auto admission.
    let fixed_rl = admitting_spec(
        1,
        json!({
            "auto_adm": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 100, "mode": "enforce" }]
            },
            "fixed_adm": {
                "share": 0.5,
                "rate_limits": [{ "by": "admission", "requests_per_minute": 4, "mode": "enforce" }]
            }
        }),
        json!([
            { "match": { "model": "fixed-model" }, "profile": "p", "admission": "fixed_adm" },
            { "match": { "model": "*" }, "profile": "p", "admission": "auto_adm" }
        ]),
    );
    let (engine, workers, members) = admitting_engine(fixed_rl, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let fixed_req = place_req(&members, "fixed-model", 0);
    assert!(engine.place(&fixed_req).is_ok());
    assert!(engine.place(&fixed_req).is_ok());
    assert!(matches!(
        engine.place(&fixed_req),
        Err(Unplaced::Shed { .. })
    ));
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "fixed-share rate-limit refusal must not lift auto found_share"
    );

    // 2. Fixed share: 0.5 scheduled load limit beside an idle share: auto admission.
    let fixed_ll = admitting_spec(
        1,
        json!({
            "auto_adm": {
                "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            },
            "fixed_adm": {
                "share": 0.5,
                "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([
            { "match": { "model": "fixed-model" }, "profile": "p", "admission": "fixed_adm" },
            { "match": { "model": "*" }, "profile": "p", "admission": "auto_adm" }
        ]),
    );
    let (engine, workers, members) = admitting_engine(fixed_ll, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let fixed_req = place_req(&members, "fixed-model", -100);
    let mut held_live = Vec::new();
    for _ in 0..4 {
        let mut placed = engine.place(&fixed_req).expect("within fixed 0.5x4x2");
        placed.sent(Side::Single);
        held_live.push(placed);
    }
    let Err(Unplaced::Held(ticket)) = engine.place(&fixed_req) else {
        panic!("5th request on fixed_adm must hold");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "fixed-share load-limit hold/ceiling must not lift auto found_share"
    );
    drop(held_live);

    // 3. Count-only rate limit (would-refuse, not enforced refusal).
    let count_only = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "count-only" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(count_only, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let req = place_req(&members, MODEL, 0);
    for _ in 0..5 {
        assert!(engine.place(&req).is_ok());
    }
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "count-only rate-limit would-refuse must not lift found_share"
    );

    // 4. Report-only load limit (no sent.* terms, never scales by share).
    let report_only = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "load.queued" }] }] }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(report_only, &catalog);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_window(
        engine,
        &workers,
        [4, 4],
        &load_reports(2, 2),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "report-only load limit at ceiling must not lift found_share"
    );

    // 5. NOT_READY worker that crossed ceiling before becoming unhealthy.
    let counting = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .finding_share();
    let not_ready = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(not_ready, &counting);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    feed_window(engine, &workers, [2, 0], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 1.0 / 16.0);
    workers[0].set_status(WorkerStatus::NotReady);
    engine.sweep(start + Duration::from_secs(6));
    feed_window(
        engine,
        &workers,
        [2, 1],
        &load_reports(2, 0),
        start + Duration::from_secs(7),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0 / 16.0,
        "NotReady worker with prior ceiling mark must not lift quiet lull share"
    );

    // 6. Lowered limit_percent crossed only by unheld traffic does not lift; holding a lower-band request does.
    let lowered = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -100, "limit_percent": 20, "size": 4, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(lowered, &counting);
    let high_req = place_req(&members, MODEL, 0);
    assert!(engine.place(&high_req).is_ok());
    feed_window(engine, &workers, [1, 1], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 1.0 / 16.0);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0 / 16.0,
        "crossing a lowered limit_percent with only unheld high-priority traffic must not lift share"
    );
    let low_req = place_req(&members, MODEL, -100);
    let Err(Unplaced::Held(ticket)) = engine.place(&low_req) else {
        panic!("lower-band request must hold once both workers cross 20% mark");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "holding a lower-band request at the lowered limit_percent must lift share to 1.0"
    );
}

#[test]
fn explicit_share_one_beside_share_auto_does_not_lift_found_share_under_16() {
    let start = Instant::now();
    let catalog = StageRegistry::builtin().holding_requests().finding_share();

    // 1. Explicit fixed share: 1.0 enforced rate limit beside an idle share: auto admission.
    let fixed_rl = admitting_spec(
        1,
        json!({
            "auto_adm": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 100, "mode": "enforce" }]
            },
            "fixed_whole": {
                "share": 1.0,
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([
            { "match": { "model": "fixed-whole" }, "profile": "p", "admission": "fixed_whole" },
            { "match": { "model": "*" }, "profile": "p", "admission": "auto_adm" }
        ]),
    );
    let (engine, workers, members) = admitting_engine(fixed_rl, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let fixed_req = place_req(&members, "fixed-whole", 0);
    assert!(engine.place(&fixed_req).is_ok());
    assert!(engine.place(&fixed_req).is_ok());
    assert!(matches!(
        engine.place(&fixed_req),
        Err(Unplaced::Shed { .. })
    ));
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "explicit share: 1.0 rate-limit refusal beside share: auto must not lift found_share"
    );

    // 2. Explicit fixed share: 1.0 scheduled load limit beside an idle share: auto admission.
    let fixed_ll = admitting_spec(
        1,
        json!({
            "auto_adm": {
                "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            },
            "fixed_whole": {
                "share": 1.0,
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([
            { "match": { "model": "fixed-whole" }, "profile": "p", "admission": "fixed_whole" },
            { "match": { "model": "*" }, "profile": "p", "admission": "auto_adm" }
        ]),
    );
    let (engine, workers, members) = admitting_engine(fixed_ll, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let fixed_req = place_req(&members, "fixed-whole", -100);
    let mut held_live = Vec::new();
    for _ in 0..4 {
        let mut placed = engine.place(&fixed_req).expect("within fixed 1.0x2x2");
        placed.sent(Side::Single);
        held_live.push(placed);
    }
    let Err(Unplaced::Held(ticket)) = engine.place(&fixed_req) else {
        panic!("5th request on fixed_whole must hold");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "explicit share: 1.0 load-limit hold/ceiling beside share: auto must not lift found_share"
    );
    drop(held_live);
}

#[test]
fn reappearing_ready_worker_with_missing_report_does_not_lift_found_share_under_16() {
    let start = Instant::now();
    let one_report = |running: i32, waiting: i32, waiting_tokens: i32| {
        let mut resp = one_rank_load(0, 0.0, 0.0);
        resp.loads[0].num_running_reqs = running;
        resp.loads[0].num_waiting_reqs = waiting;
        resp.loads[0].num_waiting_uncached_tokens = waiting_tokens;
        resp
    };

    // 1. Send+report rule crosses ceiling, goes NotReady, then becomes Ready with a missing field.
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 2,
                        "metrics": [
                            { "name": "load.waiting_uncached_tokens" },
                            { "name": "sent.requests" }
                        ]
                    }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().finding_share();
    let (engine, workers, members) = admitting_engine(spec, &catalog);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());

    let busy_queued = HashMap::from([
        (url(0), one_report(14, 2, 2)),
        (url(1), one_report(16, 0, 0)),
    ]);
    feed_window(engine, &workers, [4, 4], &busy_queued, start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    workers[0].set_status(WorkerStatus::NotReady);
    engine.sweep(start + Duration::from_secs(6));
    workers[0].set_status(WorkerStatus::Ready);

    let quiet_missing =
        HashMap::from([(url(0), one_report(1, 1, 0)), (url(1), one_report(2, 0, 0))]);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &quiet_missing,
        start + Duration::from_secs(7),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "stale pre-NotReady OVER bit paired with uncounted_bit must not lift quiet lull share"
    );

    // 2. Multi-rule admission: uncounted rule 0 must not mask counted rule 1 hitting ceiling.
    let multi = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 2,
                            "metrics": [
                                { "name": "load.waiting_uncached_tokens" },
                                { "name": "sent.requests" }
                            ]
                        },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let counting = StageRegistry::builtin()
        .counting_worker_load()
        .finding_share();
    let (engine, workers, members) = admitting_engine(multi, &counting);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());

    feed_window(engine, &workers, [1, 1], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 1.0 / 16.0);

    let quiet_multi = HashMap::from([(url(0), one_report(1, 1, 0)), (url(1), one_report(1, 0, 0))]);
    // Settle a quiet window at load [1, 1] first so rule 0 is already uncounted before rule 1 hits ceiling.
    feed_window(
        engine,
        &workers,
        [1, 1],
        &quiet_multi,
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 1.0 / 16.0);
    feed_window(
        engine,
        &workers,
        [2, 1],
        &quiet_multi,
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "counted rule 1 ceiling hit must still lift share even when rule 0 is uncounted"
    );
}

#[test]
fn binding_tracker_stays_unarmed_without_finding_share() {
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }],
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );

    for (label, catalog, set_host) in [
        ("plain", StageRegistry::builtin().holding_requests(), false),
        (
            "stating_hosts",
            StageRegistry::builtin().holding_requests().stating_hosts(),
            true,
        ),
        (
            "stating_and_finding",
            StageRegistry::builtin()
                .holding_requests()
                .stating_hosts()
                .finding_share(),
            true,
        ),
    ] {
        let (engine, _workers, members) = admitting_engine(spec.clone(), &catalog);
        if set_host {
            engine.set_hosts(NonZeroU32::new(1).expect("one"));
            engine.sweep(Instant::now());
        }
        let req = place_req(&members, MODEL, -100);
        let mut live = Vec::new();
        for _ in 0..3 {
            if let Ok(mut placed) = engine.place(&req) {
                placed.sent(Side::Single);
                live.push(placed);
            }
        }
        drop(live);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        assert_eq!(
            admitted.binding_armed_for_test(),
            (false, false),
            "{label}: binding tracker must stay unarmed and unallocated when finds_share is false"
        );
    }

    let shadow: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "live": { "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "labels": ["lane=live"],
            "profile": "live",
            "admission": "batch",
            "shadow": { "labels": ["lane=trial"], "percent": 100 }
        }]
    }))
    .expect("valid shadow spec");
    let copies = shadow.for_copies().expect("shadow binding");
    let copy_cat = StageRegistry::builtin().holding_labels().finding_share();
    let copy_applied = AppliedSpec::validate_in(&copies, &copy_cat, &[]).expect("copy validates");
    let copy_engine = InProcess::new(copy_applied);
    let copy_doc = copy_engine.in_force();
    assert!(
        !copy_doc.spec.engine().finds_share,
        "a shadow copy must not enable finds_share"
    );
    assert!(
        copy_doc.spec.engine().admitted().is_none(),
        "a shadow copy carries no admission, so there is no binding tracker to arm"
    );

    let standalone = StageRegistry::builtin().holding_requests().finding_share();
    let (engine, _workers, members) = admitting_engine(spec, &standalone);
    let req = place_req(&members, MODEL, -100);
    assert!(engine.place(&req).is_ok());
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert_eq!(
        admitted.binding_armed_for_test(),
        (true, true),
        "standalone finding_share auto admission must arm binding tracker on first room use"
    );
}

#[test]
fn not_ready_only_scheduler_hold_and_full_do_not_lift_found_share_under_16() {
    let start = Instant::now();
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 1, "timeout_ms": 1000 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let (engine, workers, members) = admitting_engine(spec, &catalog);

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    workers[0].set_status(WorkerStatus::NotReady);
    workers[1].set_status(WorkerStatus::NotReady);
    engine.sweep(start + Duration::from_secs(6));

    let req = place_req(&members, MODEL, -100);
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("first request must wait while all workers are NotReady");
    };
    assert!(matches!(
        engine.place(&req),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));
    engine.give_up(ticket, ReleaseReason::ClientGone);

    workers[0].set_status(WorkerStatus::Ready);
    workers[1].set_status(WorkerStatus::Ready);
    engine.sweep(start + Duration::from_secs(7));
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(8),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "readiness-only NotReady holds and queue-full sheds must not lift quiet lull share"
    );
}

#[test]
fn refusal_between_spec_reload_and_first_poll_lifts_found_share_under_16() {
    let start = Instant::now();
    let catalog = StageRegistry::builtin().finding_share();
    let gen1 = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(gen1, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let gen2 = admitting_spec(
        2,
        json!({
            "fresh": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "fresh" }]),
    );
    let next = AppliedSpec::validate_in(&gen2, &catalog, &[]).expect("valid gen2");
    engine.apply(next).expect("apply gen2");

    // Exceed the newly named auto rate limit before the first post-reload load publication.
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    assert!(engine.place(&req).is_ok());
    assert!(matches!(engine.place(&req), Err(Unplaced::Shed { .. })));

    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "refusal between spec reload and first fresh publication must lift under-16 share"
    );
}

#[test]
fn request_sized_auto_load_limit_refusal_lifts_found_share_under_16() {
    let start = Instant::now();
    let one_worker_reports = |running: i32| {
        let mut resp = one_rank_load(0, 0.0, 0.0);
        resp.loads[0].num_running_reqs = running;
        HashMap::from([(url(0), resp)])
    };
    let cap_spec = |admission: Value| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": {
                    "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                    "pick": "round-robin"
                }
            },
            "admissions": { "batch": admission },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
        }))
        .expect("valid cap spec")
    };
    let setup_one = |spec: PolicySpec, catalog: &StageRegistry| {
        let reg = registry(1);
        let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
        let applied = AppliedSpec::validate_in(&spec, catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        engine.set_registry(handed(&reg));
        let members = PublishedList::new(Arc::clone(&workers));
        (engine, workers, members)
    };
    let feed_one = |engine: &InProcess,
                    workers: &[Arc<dyn Worker>],
                    own: usize,
                    reports: &HashMap<String, WorkerLoadResponse>,
                    from: Instant| {
        while workers[0].load() < own {
            workers[0].increment_load();
        }
        while workers[0].load() > own {
            workers[0].decrement_load();
        }
        for s in 0..=5 {
            publish_reports_with_workers(engine, workers, reports);
            engine.sweep(from + Duration::from_secs(s));
        }
    };
    fn sized_req<'a>(
        members: &'a PublishedList,
        tokens: &'a [u32],
        priority: i32,
    ) -> PlaceRequest<'a> {
        PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            priority,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        }
    }

    // 1. Unscheduled sent.tokens + request.prompt_tokens shed (600 live + 500 >= 1000) lifts share without latching worker overload.
    let auto_sized = cap_spec(json!({
        "load_limits": {
            "single": [{
                "limit": 1000,
                "metrics": [
                    { "name": "sent.tokens" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }
    }));
    let catalog = StageRegistry::builtin().finding_share();
    let (engine, workers, members) = setup_one(auto_sized, &catalog);
    feed_one(engine, &workers, 4, &one_worker_reports(16), start);
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_one(
        engine,
        &workers,
        2,
        &one_worker_reports(2),
        start + Duration::from_secs(6),
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    let tokens_600 = vec![1_u32; 600];
    let tokens_500 = vec![1_u32; 500];
    let tokens_300 = vec![1_u32; 300];
    let mut first = engine
        .place(&sized_req(&members, &tokens_600, 0))
        .expect("600 < 1000 fits");
    first.sent(Side::Single);
    assert!(matches!(
        engine.place(&sized_req(&members, &tokens_500, 0)),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    let mut small = engine
        .place(&sized_req(&members, &tokens_300, 0))
        .expect("worker must not latch overloaded after sized refusal");
    small.sent(Side::Single);
    drop((first, small));

    feed_one(
        engine,
        &workers,
        2,
        &one_worker_reports(2),
        start + Duration::from_secs(12),
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "request-sized refusal by auto send-based load limit must lift under-16 share"
    );

    // 2. Report-only load.running + request.prompt_tokens shed beside an armed auto send rule must not lift share.
    let report_sized = cap_spec(json!({
        "load_limits": {
            "single": [
                { "limit": 100, "metrics": [{ "name": "sent.requests" }] },
                {
                    "limit": 1000,
                    "metrics": [
                        { "name": "load.running", "multiplier": 50 },
                        { "name": "request.prompt_tokens" }
                    ]
                }
            ]
        }
    }));
    let (engine, workers, members) = setup_one(report_sized, &catalog);
    feed_one(engine, &workers, 4, &one_worker_reports(16), start);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let tokens_100 = vec![1_u32; 100];
    let fit = engine
        .place(&sized_req(&members, &tokens_100, 0))
        .expect("800 + 100 < 1000 must fit so standing overload is not set");
    drop(fit);
    assert_eq!(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .binding_armed_for_test(),
        (true, true),
        "nonbinding sent.requests rule must arm the binding tracker"
    );
    assert!(matches!(
        engine.place(&sized_req(&members, &tokens_300, 0)),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    feed_one(
        engine,
        &workers,
        2,
        &one_worker_reports(2),
        start + Duration::from_secs(6),
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "report-only request-sized refusal must not lift under-16 share"
    );

    // 3. Scheduled first-fit queue keeping a 60-token ticket waiting against 50/100 live load lifts share.
    let scheduled_sized = cap_spec(json!({
        "load_limits": {
            "single": [{
                "limit": 100,
                "metrics": [
                    { "name": "candidate.in_flight", "multiplier": 10 },
                    { "name": "request.max_output_tokens" }
                ]
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{
                "priority": -1,
                "size": 4,
                "timeout_ms": 60_000,
                "starvation_threshold_ms": 50_000,
                "order": "first-fit"
            }]
        }
    }));
    let holding_cat = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .finding_share();
    let (engine, workers, members) = setup_one(scheduled_sized, &holding_cat);
    let out_req = |max_output_tokens: u32| PlaceRequest {
        priority: -100,
        max_output_tokens,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert!(engine.place(&out_req(0)).is_ok());
    feed_one(engine, &workers, 10, &one_worker_reports(40), start);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let Err(Unplaced::Held(ticket)) = engine.place(&out_req(60)) else {
        panic!("60-token request must hold while worker sits at 100/100");
    };
    feed_one(
        engine,
        &workers,
        10,
        &one_worker_reports(40),
        start + Duration::from_secs(6),
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    // Dropping load 10->5 clears persistent OVER (50 < 90 reopen mark) while taken_on still rejects the 60-token ticket.
    while workers[0].load() > 5 {
        workers[0].decrement_load();
    }
    engine.sweep(start + Duration::from_secs(12));
    engine.give_up(ticket, ReleaseReason::ClientGone);
    feed_one(
        engine,
        &workers,
        2,
        &one_worker_reports(2),
        start + Duration::from_secs(13),
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "scheduled sized queue hold by auto send-based limit must lift under-16 share"
    );
}

#[test]
fn spec_reload_rebaselines_binding_counts_without_false_lift_or_lockout() {
    let start = Instant::now();
    let catalog = StageRegistry::builtin().finding_share();

    // 1. Fixed share: 0.5 with historical refusal promoted to share: auto during a quiet lull.
    let gen1 = admitting_spec(
        1,
        json!({
            "batch": {
                "share": 0.5,
                "rate_limits": [{ "by": "admission", "requests_per_minute": 4, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(gen1, &catalog);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    assert!(engine.place(&req).is_ok());
    assert!(matches!(engine.place(&req), Err(Unplaced::Shed { .. })));
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let gen2 = admitting_spec(
        2,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 100, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let next = AppliedSpec::validate_in(&gen2, &catalog, &[]).expect("valid gen2");
    engine.apply(next).expect("apply gen2");
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "inherited fixed-share refusals must not cause a false lift after reload"
    );

    // 2. Renaming a high-refusal admission resets baseline so the first refusal on the new name lifts.
    let gen1 = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(gen1, &catalog);
    let req = place_req(&members, MODEL, 0);
    for _ in 0..10 {
        let _ = engine.place(&req);
    }
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let gen2 = admitting_spec(
        2,
        json!({
            "fresh": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "fresh" }]),
    );
    let next = AppliedSpec::validate_in(&gen2, &catalog, &[]).expect("valid renamed gen2");
    engine.apply(next).expect("apply renamed gen2");
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    assert!(engine.place(&req).is_ok());
    assert!(matches!(engine.place(&req), Err(Unplaced::Shed { .. })));
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "first refusal on renamed admission lifts share without high-watermark lockout"
    );

    // 3. Refusal across unchanged or empty load polls is preserved until the next fresh snapshot.
    let gen1 = admitting_spec(
        1,
        json!({
            "batch": {
                "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let (engine, workers, members) = admitting_engine(gen1, &catalog);
    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    let req = place_req(&members, MODEL, 0);
    assert!(engine.place(&req).is_ok());
    assert!(engine.place(&req).is_ok());
    assert!(matches!(engine.place(&req), Err(Unplaced::Shed { .. })));
    engine.sweep(start + Duration::from_secs(6));
    publish_reports(engine, &HashMap::new());
    engine.sweep(start + Duration::from_secs(7));
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(8),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "refusal across unchanged and empty polls still lifts the next fresh window"
    );
}

#[test]
fn a_found_share_recovers_at_or_above_16_without_a_binding_limit() {
    let start = Instant::now();
    let engine = standalone_engine();
    let reg = registry(2);
    let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
    engine.set_registry(handed(&reg));

    feed_window(engine, &workers, [4, 4], &load_reports(16, 0), start, 5);
    assert_eq!(engine.found_share_for_test(), 0.25);
    feed_window(
        engine,
        &workers,
        [2, 2],
        &load_reports(2, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(engine.found_share_for_test(), 0.25);

    feed_window(
        engine,
        &workers,
        [8, 8],
        &load_reports(8, 0),
        start + Duration::from_secs(12),
        5,
    );
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "busy >= 16 solo window recovers to 1.0 without any binding limit"
    );
}

#[test]
fn overflow_safe_accumulation_and_zero_load_reports() {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    let huge = u64::MAX / 2 + 1;
    assert_eq!(share.read(huge, huge, false, false, start), None);
    assert_eq!(
        share.read(huge, huge, false, false, start + Duration::from_secs(5)),
        Some(1.0)
    );

    let (start, mut zero) = (Instant::now(), FoundShare::default());
    for s in 0..=11 {
        let _ = zero.read(0, 0, false, false, start + Duration::from_secs(s));
    }
    assert_eq!(
        zero.read(0, 64, false, false, start + Duration::from_secs(12)),
        None
    );
}

#[test]
fn first_fit_waiting_ticket_binding_is_order_independent() {
    let start = Instant::now();
    let one_worker_reports = |running: i32| {
        let mut resp = one_rank_load(0, 0.0, 0.0);
        resp.loads[0].num_running_reqs = running;
        HashMap::from([(url(0), resp)])
    };
    let make_spec = |rules: Value| -> PolicySpec {
        serde_json::from_value(json!({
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
                    "load_limits": { "single": rules },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{
                            "priority": -1,
                            "size": 4,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 50_000,
                            "order": "first-fit"
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
        }))
        .expect("valid spec")
    };
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .finding_share();

    let report_rule = json!({
        "limit": 100,
        "metrics": [
            { "name": "load.running", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    });
    let send_50 = json!({
        "limit": 100,
        "metrics": [
            { "name": "candidate.in_flight", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    });
    let send_250 = json!({
        "limit": 300,
        "metrics": [
            { "name": "candidate.in_flight", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    });

    for (label, rules, init_own, init_rep, expect_share) in [
        (
            "report-first then binding send",
            json!([report_rule, send_50]),
            10_usize,
            40_i32,
            1.0_f64,
        ),
        (
            "binding send then report",
            json!([send_50, report_rule]),
            10_usize,
            40_i32,
            1.0_f64,
        ),
        (
            "report-first then nonbinding send",
            json!([report_rule, send_250]),
            30_usize,
            120_i32,
            0.25_f64,
        ),
    ] {
        let reg = registry(1);
        let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
        let applied =
            AppliedSpec::validate_in(&make_spec(rules), &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        engine.set_registry(handed(&reg));
        let members = PublishedList::new(Arc::clone(&workers));
        let feed_one = |own: usize, rep: i32, from: Instant| {
            while workers[0].load() < own {
                workers[0].increment_load();
            }
            while workers[0].load() > own {
                workers[0].decrement_load();
            }
            let reports = one_worker_reports(rep);
            for s in 0..=5 {
                publish_reports_with_workers(engine, &workers, &reports);
                engine.sweep(from + Duration::from_secs(s));
            }
        };
        let out_req = |max_output_tokens: u32, ticket| PlaceRequest {
            priority: -100,
            max_output_tokens,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };

        assert!(engine.place(&out_req(0, None)).is_ok());
        feed_one(init_own, init_rep, start);
        assert_eq!(engine.found_share_for_test(), 0.25);

        let Err(Unplaced::Held(ticket)) = engine.place(&out_req(60, None)) else {
            panic!("{label}: 60-token request must hold while worker is at ceiling");
        };
        // Absorb the initial hold hit before testing the 50-free wake check.
        feed_one(init_own, init_rep, start + Duration::from_secs(6));
        assert_eq!(engine.found_share_for_test(), 0.25);

        // Both rules now clear standing overload with 50 free on report_rule and 50 (or 250) on send.
        while workers[0].load() > 5 {
            workers[0].decrement_load();
        }
        publish_reports_with_workers(engine, &workers, &one_worker_reports(5));
        engine.sweep(start + Duration::from_secs(12));
        assert!(
            matches!(
                engine.place(&out_req(60, Some(ticket))),
                Err(Unplaced::Held(_))
            ),
            "{label}: 60-token ticket must remain vetoed with only 50 units free"
        );
        engine.give_up(ticket, ReleaseReason::ClientGone);

        feed_one(2, 2, start + Duration::from_secs(13));
        assert_eq!(
            engine.found_share_for_test(),
            expect_share,
            "{label}: waiting ticket binding accounting must match send-rule rejection"
        );
    }
}

#[test]
fn post_veto_binding_skips_worker_load_reads() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use smg_worker::test_support::{count_worker_reads, ready_worker, WorkerRegistry};

    let start = Instant::now();
    let make_spec = |rules: Value| -> PolicySpec {
        serde_json::from_value(json!({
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
                    "load_limits": { "single": rules },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{
                            "priority": -1,
                            "size": 4,
                            "timeout_ms": 60_000,
                            "starvation_threshold_ms": 50_000,
                            "order": "first-fit"
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
        }))
        .expect("valid spec")
    };
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .finding_share();

    let report_rule = json!({
        "limit": 100,
        "metrics": [
            { "name": "load.running", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    });
    let send_250 = json!({
        "limit": 300,
        "metrics": [
            { "name": "candidate.in_flight", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    });
    let send_tokens_only = json!({
        "limit": 1000,
        "metrics": [
            { "name": "candidate.in_flight", "multiplier": 10 },
            { "name": "sent.tokens" }
        ]
    });
    let prompt_400 = vec![1_u32; 400];

    for (label, rules, init_own, init_rep, check_own, prompt, expect_share) in [
        (
            "report-first then nonbinding candidate.in_flight with request terms",
            json!([report_rule, send_250]),
            30_usize,
            120_i32,
            5_usize,
            &[][..],
            0.25_f64,
        ),
        (
            "report-first then binding candidate.in_flight + sent.tokens without request terms",
            json!([report_rule, send_tokens_only]),
            100_usize,
            400_i32,
            70_usize,
            &prompt_400[..],
            1.0_f64,
        ),
        (
            "report-first then nonbinding candidate.in_flight + sent.tokens without request terms",
            json!([report_rule, send_tokens_only]),
            100_usize,
            400_i32,
            10_usize,
            &prompt_400[..],
            0.25_f64,
        ),
    ] {
        let reads = Arc::new(AtomicUsize::new(0));
        let reg = Arc::new(WorkerRegistry::new());
        for i in 0..2 {
            let w = count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads));
            let _ = reg.register(w);
        }
        let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
        let applied =
            AppliedSpec::validate_in(&make_spec(rules), &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        engine.set_registry(handed(&reg));
        let members = PublishedList::new(Arc::clone(&workers));
        let reports_for = |running: i32| -> HashMap<String, WorkerLoadResponse> {
            workers
                .iter()
                .map(|w| {
                    let mut resp = one_rank_load(0, 0.0, 0.0);
                    resp.loads[0].num_running_reqs = running;
                    (w.url().to_owned(), resp)
                })
                .collect()
        };
        let feed_all = |own: usize, rep: i32, from: Instant| {
            for w in workers.iter() {
                while w.load() < own {
                    w.increment_load();
                }
                while w.load() > own {
                    w.decrement_load();
                }
            }
            let reports = reports_for(rep);
            for s in 0..=5 {
                publish_reports_with_workers(engine, &workers, &reports);
                engine.sweep(from + Duration::from_secs(s));
            }
        };
        let make_req = |tokens: &'static [u32], max_output_tokens: u32, ticket| PlaceRequest {
            priority: -100,
            max_output_tokens,
            ticket,
            prompt: Prompt {
                tokens: (!tokens.is_empty()).then_some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let prompt_static: &'static [u32] = if prompt.is_empty() {
            &[]
        } else {
            Box::leak(prompt.to_vec().into_boxed_slice())
        };

        assert!(engine.place(&make_req(&[], 0, None)).is_ok());
        feed_all(init_own, init_rep, start);
        assert_eq!(engine.found_share_for_test(), 0.25);

        let Err(Unplaced::Held(ticket)) = engine.place(&make_req(&[], 60, None)) else {
            panic!("{label}: request must hold while workers sit at ceiling");
        };
        feed_all(init_own, init_rep, start + Duration::from_secs(6));
        assert_eq!(engine.found_share_for_test(), 0.25);

        for w in workers.iter() {
            while w.load() > check_own {
                w.decrement_load();
            }
        }
        publish_reports_with_workers(engine, &workers, &reports_for(5));
        engine.sweep(start + Duration::from_secs(12));

        let in_force = engine.in_force();
        let admitted = in_force.spec.engine().admitted().expect("admitted");
        let hits_before = admitted.found_binding().0;
        reads.store(0, SeqCst);
        let held = engine.place(&make_req(prompt_static, 60, None));
        let post_veto_reads = reads.load(SeqCst);
        let hits_after = admitted.found_binding().0;
        let Err(Unplaced::Held(ticket2)) = held else {
            panic!("{label}: 60-token arrival must remain vetoed by report_rule, got {held:?}");
        };
        assert_eq!(
            post_veto_reads, 0,
            "{label}: post-veto binding check must not call Worker::load() under the ticket file lock"
        );
        assert_eq!(
            hits_after > hits_before,
            expect_share > 0.25,
            "{label}: measured engine.place must produce the expected binding-hit delta before cleanup (before={hits_before}, after={hits_after})"
        );
        engine.give_up(ticket, ReleaseReason::ClientGone);
        engine.give_up(ticket2, ReleaseReason::ClientGone);

        feed_all(2, 2, start + Duration::from_secs(13));
        assert_eq!(
            engine.found_share_for_test(),
            expect_share,
            "{label}: post-veto binding accounting must derive from maintained headroom"
        );
    }
}

#[test]
fn concurrent_lower_band_release_between_admit_and_count_still_lifts_found_share() {
    use super::super::hold::tests::after_admit;

    let start = Instant::now();
    let one_worker_reports = |running: i32| {
        let mut resp = one_rank_load(0, 0.0, 0.0);
        resp.loads[0].num_running_reqs = running;
        HashMap::from([(url(0), resp)])
    };
    let spec = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 1, "timeout_ms": 60_000, "limit_percent": 50 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let catalog = StageRegistry::builtin().holding_requests().finding_share();

    let setup = || {
        let reg = registry(1);
        let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        engine.set_registry(handed(&reg));
        let members: &'static PublishedList =
            Box::leak(Box::new(PublishedList::new(Arc::clone(&workers))));
        (engine, workers, members)
    };
    let feed_one = |engine: &InProcess, workers: &[Arc<dyn Worker>], own: usize, rep: i32, from| {
        while workers[0].load() < own {
            workers[0].increment_load();
        }
        while workers[0].load() > own {
            workers[0].decrement_load();
        }
        let reports = one_worker_reports(rep);
        for s in 0..=5 {
            publish_reports_with_workers(engine, workers, &reports);
            engine.sweep(from + Duration::from_secs(s));
        }
    };

    // 1. Held outcome: lowered ceiling clears after tickets::admit releases lock and before hold::count.
    let (engine, workers, members) = setup();
    feed_one(engine, &workers, 4, 16, start);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let mut live = engine
        .place(&place_req(members, MODEL, 0))
        .expect("priority 0 fits under ceiling 2");
    live.sent(Side::Single);
    assert_eq!(
        engine
            .in_force()
            .spec
            .engine()
            .admitted()
            .expect("admitted")
            .found_binding(),
        (0, false),
        "lower-only crossing must not pre-bump binding hits"
    );

    after_admit(move || drop(live));
    let Err(Unplaced::Held(ticket)) = engine.place(&place_req(members, MODEL, -10)) else {
        panic!("lower-band request must hold under lowered ceiling 1");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);

    feed_one(engine, &workers, 2, 2, start + Duration::from_secs(6));
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "concurrent release after Held must not erase lower-band binding evidence"
    );

    // 2. Full outcome: lowered ceiling clears after tickets::admit decides Full and before hold::count.
    let full_spec = admitting_spec(
        1,
        json!({
            "batch": {
                "load_limits": { "single": [{ "limit": 8, "metrics": [{ "name": "candidate.in_flight" }] }] },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 1, "timeout_ms": 60_000, "limit_percent": 50 }]
                }
            }
        }),
        json!([{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]),
    );
    let counting_cat = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load()
        .finding_share();
    let reg = registry(1);
    let workers: Arc<[Arc<dyn Worker>]> = reg.get_all().into();
    let applied = AppliedSpec::validate_in(&full_spec, &counting_cat, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    engine.set_registry(handed(&reg));
    let members = PublishedList::new(Arc::clone(&workers));
    assert!(engine.place(&place_req(&members, MODEL, 0)).is_ok());
    feed_one(engine, &workers, 4, 16, start);
    assert_eq!(engine.found_share_for_test(), 0.25);

    let Err(Unplaced::Held(first_ticket)) = engine.place(&place_req(&members, MODEL, -10)) else {
        panic!("first lower-band request must fill size-1 queue");
    };
    feed_one(engine, &workers, 4, 16, start + Duration::from_secs(6));
    assert_eq!(engine.found_share_for_test(), 0.25);

    let w0 = Arc::clone(&workers[0]);
    after_admit(move || {
        while w0.load() > 0 {
            w0.decrement_load();
        }
    });
    assert!(matches!(
        engine.place(&place_req(&members, MODEL, -10)),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));
    engine.give_up(first_ticket, ReleaseReason::ClientGone);

    feed_one(engine, &workers, 2, 2, start + Duration::from_secs(12));
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "concurrent release after Full must not erase lower-band binding evidence"
    );
}

#[test]
fn pd_lowered_prefill_with_open_peer_and_not_ready_decoders_does_not_lift_found_share() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, model_card::ModelCard,
        test_support::no_health_check, worker::WorkerType,
    };

    use crate::engine::{PairAdmission, PairLists, PartnerClasses};

    #[derive(Debug)]
    struct Open;
    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }
        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    let make_worker = |addr: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let w = Arc::new(
            <BasicWorkerBuilder>::new(addr)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(worker_type)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let reg = registry(0);
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([
        make_worker("http://p0:8000", WorkerType::Prefill),
        make_worker("http://p1:8000", WorkerType::Prefill),
    ]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        make_worker("http://d0:8000", WorkerType::Decode),
        make_worker("http://d1:8000", WorkerType::Decode),
    ]);
    for w in prefills.iter().chain(decodes.iter()) {
        let _ = reg.register(Arc::clone(w));
    }
    let all_workers: Arc<[Arc<dyn Worker>]> =
        prefills.iter().chain(decodes.iter()).cloned().collect();

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "round-robin" },
            "d": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 1, "timeout_ms": 1000, "limit_percent": 50 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "batch"
        }]
    }))
    .expect("valid pd spec");
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    engine.set_registry(handed(&reg));

    let pre_list = PublishedList::new(Arc::clone(&prefills));
    let dec_list = PublishedList::new(Arc::clone(&decodes));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let pair_req = |priority: i32| PlaceRequest {
        priority,
        ..PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists {
                prefill: pre_list.lent(),
                decode: dec_list.lent(),
                classes: &classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            }),
        )
    };
    let feed_pd = |own_each: usize, rep_each: i32, from: Instant| {
        for w in all_workers.iter() {
            while w.load() < own_each {
                w.increment_load();
            }
            while w.load() > own_each {
                w.decrement_load();
            }
        }
        let reports: HashMap<String, WorkerLoadResponse> = all_workers
            .iter()
            .map(|w| {
                let mut resp = one_rank_load(0, 0.0, 0.0);
                resp.loads[0].num_running_reqs = rep_each;
                (w.url().to_owned(), resp)
            })
            .collect();
        for s in 0..=5 {
            publish_reports_with_workers(engine, &all_workers, &reports);
            engine.sweep(from + Duration::from_secs(s));
        }
    };

    let start = Instant::now();
    feed_pd(2, 8, start);
    assert_eq!(engine.found_share_for_test(), 0.25);

    // One prefill crosses lowered ceiling 1 while the second prefill still has room.
    let mut one_pre = engine
        .place(&pair_req(0))
        .expect("priority 0 fits on one prefill and one decode");
    one_pre.sent(Side::Prefill);
    decodes[0].set_status(WorkerStatus::NotReady);
    decodes[1].set_status(WorkerStatus::NotReady);
    engine.sweep(start + Duration::from_secs(6));

    let Err(Unplaced::Held(ticket)) = engine.place(&pair_req(-10)) else {
        panic!("PD request must hold when all decoders are NotReady");
    };
    assert!(matches!(
        engine.place(&pair_req(-10)),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));
    drop(one_pre);
    engine.give_up(ticket, ReleaseReason::ClientGone);
    decodes[0].set_status(WorkerStatus::Ready);
    decodes[1].set_status(WorkerStatus::Ready);
    engine.sweep(start + Duration::from_secs(7));

    feed_pd(1, 1, start + Duration::from_secs(8));
    assert_eq!(
        engine.found_share_for_test(),
        0.25,
        "one prefill over lowered ceiling must not make a NotReady-decoder hold or full shed lift share"
    );

    // Converse: both prefills cross lowered ceiling 1 while decoders stay Ready -> genuine binding hold lifts share.
    let mut p0 = engine.place(&pair_req(0)).expect("first priority 0 fits");
    p0.sent(Side::Prefill);
    let mut p1 = engine.place(&pair_req(0)).expect("second priority 0 fits");
    p1.sent(Side::Prefill);
    let Err(Unplaced::Held(ticket)) = engine.place(&pair_req(-10)) else {
        panic!("PD request must hold when both prefills exceed lowered ceiling");
    };
    drop((p0, p1));
    engine.give_up(ticket, ReleaseReason::ClientGone);

    feed_pd(1, 1, start + Duration::from_secs(14));
    assert_eq!(
        engine.found_share_for_test(),
        1.0,
        "genuine PD hold caused by both prefills exceeding lowered ceiling must lift under-16 share"
    );
}
