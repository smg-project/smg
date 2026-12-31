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

use super::{
    admitting,
    ended::{asked, reported},
    pool,
    shared::passing_to,
    stock,
};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{
            admitted::FoundShare,
            lists::PublishedList,
            membership::tests::{handed, registry},
            task::tests::{publish_reports, publish_reports_with_workers, url},
            InProcess,
        },
        DecisionEngine,
    },
    stages::registry::StageRegistry,
};

fn finding(limit: u32) -> (&'static InProcess, PublishedList) {
    let metrics = json!([{ "name": "load.queued" }, { "name": "sent.requests" }]);
    let load_limits = json!({ "single": [{ "limit": limit, "metrics": metrics }] });
    let document = admitting(stock("round_robin"), 1, load_limits);
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(applied.expect("valid spec"))));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 0);
    (engine, members)
}

fn load_reports(running: i32, waiting: i32) -> HashMap<String, WorkerLoadResponse> {
    (0..2)
        .map(|at| {
            let mut report = one_rank_load(0, 0.0, 0.0);
            report.loads[0].num_running_reqs = running;
            report.loads[0].num_waiting_reqs = waiting;
            (url(at), report)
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
    for (at, worker) in reg.get_all().into_iter().enumerate() {
        (0..own[at]).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));
    for second in 0..=seconds {
        publish_reports(engine, reports);
        engine.sweep(start + Duration::from_secs(second));
    }
}

/// Registers two workers with `own` in flight each and drives `seconds` of fresh snapshots.
fn feed_running(engine: &InProcess, own: usize, running: i32, seconds: u64) {
    feed_each(
        engine,
        [own, own],
        &load_reports(running, 0),
        Instant::now(),
        seconds,
    );
}

#[test]
fn a_gateway_alone_finds_its_share_from_the_running_its_workers_report() {
    for (gateways, part) in [(2, 64), (16, 8)] {
        let (engine, members) = finding(64);
        feed_running(engine, 8, 8 * gateways, 5);
        let flying = passing_to(engine, &members, 128);
        assert_eq!(flying.len(), part, "its part of 128 among {gateways}");
    }
}

#[test]
fn a_busy_gateway_and_a_quiet_one_find_their_parts_of_a_skewed_share() {
    for (own, running, part) in [(24, 40, 120), (16, 40, 80)] {
        let (engine, members) = finding(100);
        feed_running(engine, own, running, 5);
        let flying = passing_to(engine, &members, 200);
        assert_eq!(flying.len(), part, "{own}/{running} of 200");
    }
}

fn window_end(own: u64, running: u64) -> Option<f64> {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    for second in 0..5 {
        let _ = share.read(own, running, start + Duration::from_secs(second));
    }
    share.read(own, running, start + Duration::from_secs(5))
}

#[test]
fn a_found_share_moves_on_no_read_alone() {
    let (start, mut share) = (Instant::now(), FoundShare::default());
    for second in 0..5 {
        let at = start + Duration::from_secs(second);
        assert_eq!(share.read(8, 32, at), None, "a read alone, at {second} s");
    }
    assert_eq!(
        share.read(8, 32, start + Duration::from_secs(5)),
        Some(0.25)
    );

    let (engine, members) = finding(64);
    let registry = registry(2);
    for worker in registry.get_all() {
        (0..8).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&registry));
    publish_reports(engine, &load_reports(32, 0));
    for second in 0..=5 {
        engine.sweep(start + Duration::from_secs(second));
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "one snapshot stays at 1.0 across sweeps"
    );
}

#[test]
fn a_found_share_is_a_64th_at_the_least() {
    assert_eq!(window_end(1, 1_000), Some(1.0 / 64.0));
    assert_eq!(window_end(1, 100), Some(1.0 / 64.0));
}

#[test]
fn a_found_share_is_the_whole_at_the_most() {
    assert_eq!(window_end(100, 32), Some(1.0));
}

#[test]
fn a_found_share_stays_where_its_workers_run_under_16_on_a_windows_mean() {
    assert_eq!(window_end(1, 15), None);
}

#[test]
fn a_new_gateway_with_windows_of_own_zero_keeps_its_start_value_and_does_not_warn() {
    let (engine, members) = finding(64);
    let said = logged(|| feed_running(engine, 0, 32, 11));
    let warned: Vec<_> = said
        .lines()
        .filter(|line| line.contains(" WARN "))
        .collect();
    assert!(warned.is_empty(), "idle startup must not warn: {warned:?}");
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "keeps start value 1.0 across startup windows of own=0"
    );
}

#[test]
fn an_idle_gateway_beside_busy_peers_caps_at_half_without_warning_and_returns_at_half() {
    let (engine, members) = finding(64);
    let said = logged(|| feed_running(engine, 0, 32, 41));
    let warned: Vec<_> = said
        .lines()
        .filter(|line| line.contains(" WARN "))
        .collect();
    assert!(warned.is_empty(), "idle gateway must not warn: {warned:?}");
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "idle >= 30 s beside busy peers caps stale 1.0 to 0.5, not 1.0 and not 1/64"
    );

    let (shared, shared_members) = finding(64);
    let reg = registry(2);
    let workers = reg.get_all();
    for worker in &workers {
        (0..8).for_each(|_| worker.increment_load());
    }
    shared.set_registry(handed(&reg));
    let reports = load_reports(32, 0);
    let start = Instant::now();
    for second in 0..=5 {
        publish_reports(shared, &reports);
        shared.sweep(start + Duration::from_secs(second));
    }
    assert_eq!(passing_to(shared, &shared_members, 128).len(), 32);
    for worker in &workers {
        (0..8).for_each(|_| worker.decrement_load());
    }
    for second in 6..=47 {
        publish_reports(shared, &reports);
        shared.sweep(start + Duration::from_secs(second));
    }
    assert_eq!(
        passing_to(shared, &shared_members, 128).len(),
        32,
        "prior share <= 0.5 stays 0.25 across long idle beside busy peers"
    );
}

#[test]
fn under_queued_servers_gateways_found_shares_sum_to_one() {
    let sends_only = || {
        let load_limits =
            json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
        let document = admitting(stock("round_robin"), 1, load_limits);
        let catalog = StageRegistry::builtin().holding_requests().finding_share();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(applied.expect("valid spec"))));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        asked(engine, &members);
        (engine, members)
    };

    let reports = load_reports(20, 30);
    let mut sum = 0.0;
    for own in [[37, 38], [13, 12]] {
        let (engine, members) = sends_only();
        feed_each(engine, own, &reports, Instant::now(), 5);
        sum += passing_to(engine, &members, 200).len() as f64 / 200.0;
    }
    assert!(
        (sum - 1.0).abs() <= 0.01,
        "2 skewed gateways over queued servers (waiting > running): sum {sum}"
    );

    let reports = load_reports(12, 20);
    let mut sum = 0.0;
    for _ in 0..4 {
        let (engine, members) = sends_only();
        feed_each(engine, [8, 8], &reports, Instant::now(), 5);
        sum += passing_to(engine, &members, 200).len() as f64 / 200.0;
    }
    assert!(
        (sum - 1.0).abs() <= 0.01,
        "4 even gateways over queued servers (waiting > running): sum {sum}"
    );
}

#[test]
fn a_report_without_a_waiting_count_falls_back_to_running_and_skips_excluded_ranks() {
    let omitted: SchedulerLoadSnapshot =
        serde_json::from_str(r#"{"dp_rank":0,"num_running_reqs":16}"#).expect("valid json");
    assert_eq!(omitted.num_waiting_reqs, 0);
    let make =
        |mut row: SchedulerLoadSnapshot, stale: bool| -> HashMap<String, WorkerLoadResponse> {
            (0..2)
                .map(|at| {
                    let mut loads = vec![row.clone()];
                    if stale {
                        loads.push(SchedulerLoadSnapshot {
                            dp_rank: 1,
                            num_running_reqs: 100,
                            num_waiting_reqs: 100,
                            verdict_excluded: true,
                            ..Default::default()
                        });
                    }
                    row.dp_rank = 0;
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

    let (engine, members) = finding(64);
    feed_each(
        engine,
        [8, 8],
        &make(omitted.clone(), false),
        Instant::now(),
        5,
    );
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "omitted num_waiting_reqs falls back to running"
    );

    let mut negative = omitted.clone();
    negative.num_waiting_reqs = -8;
    let (engine, members) = finding(64);
    feed_each(engine, [8, 8], &make(negative, true), Instant::now(), 5);
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "negative waiting clamps to 0 and verdict_excluded rank is skipped"
    );

    let mut only_excluded = make(omitted, false);
    only_excluded.get_mut(&url(1)).expect("worker 1").loads[0].verdict_excluded = true;
    let (engine, members) = finding(64);
    feed_each(engine, [8, 8], &only_excluded, Instant::now(), 5);
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "worker with no current rank does not inflate own while adding 0 to reported"
    );
}

fn said_over(windows: &[(u64, u64, usize)]) -> Vec<String> {
    let (start, mut share, mut second) = (Instant::now(), FoundShare::default(), 0);
    let said = logged(|| {
        for &(own, running, count) in windows {
            for _ in 0..count * 6 {
                let _ = share.read(own, running, start + Duration::from_secs(second));
                second += 1;
            }
        }
    });
    said.lines()
        .filter(|line| line.contains(" WARN "))
        .map(str::to_owned)
        .collect()
}

#[test]
fn a_gateway_under_60_percent_of_its_workers_running_for_30_s_warns_once() {
    let catalog = StageRegistry::builtin().finding_share();
    let applied = AppliedSpec::validate_in(&stock("round_robin"), &catalog, &[]);
    let engine = InProcess::new(applied.expect("a spec with no admission"));
    let said = logged(|| feed_running(&engine, 4, 16, 60));
    let warned: Vec<_> = said
        .lines()
        .filter(|line| line.contains(" WARN "))
        .collect();
    assert_eq!(warned.len(), 1, "once across ten low windows: {warned:?}");
    assert!(warned[0].contains("about 4 gateways send to the same workers"));
    assert!(warned[0].contains("--grand-central-address) places for all of them"));
}

#[test]
fn a_gateway_warns_again_only_once_its_share_rose_over_60_percent() {
    let warned = said_over(&[
        (8, 32, 7),
        (4, 8, 1),
        (16, 32, 1),
        (8, 32, 7),
        (24, 32, 1),
        (8, 32, 7),
    ]);
    assert_eq!(warned.len(), 2, "once each side of the rise: {warned:?}");
}

#[test]
fn a_copy_engine_under_finding_share_does_not_emit_a_duplicate_warning() {
    let spec: crate::document::PolicySpec = serde_json::from_value(json!({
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
    let applied = AppliedSpec::validate_in(&copies, &catalog, &[]);
    let engine = InProcess::new(applied.expect("copy spec validates"));
    let said = logged(|| feed_running(&engine, 4, 16, 60));
    let warned: Vec<_> = said
        .lines()
        .filter(|line| line.contains(" WARN "))
        .collect();
    assert!(warned.is_empty(), "copy engine must not warn: {warned:?}");
}

#[test]
fn a_gateway_at_10s_and_15s_poll_cadences_with_jitter_finds_its_share_and_warns_once() {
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
                if let Some(s) = share.read(16, 64, start + Duration::from_millis(ms)) {
                    updates.push((ms, s));
                }
            }
        });
        assert!(
            updates.first() == Some(&(ticks_ms[1], 0.25)),
            "{cadence}: expected first share 0.25 at {} ms, got {updates:?}",
            ticks_ms[1]
        );
        let warned: Vec<_> = said
            .lines()
            .filter(|line| line.contains(" WARN "))
            .collect();
        assert_eq!(warned.len(), 1, "{cadence}: must warn once: {warned:?}");
        assert!(warned[0].contains("about 4 gateways"));
    }

    for (label, ticks_ms, expect_ms) in [
        (
            "10s+late-poll",
            &[0_u64, 10_000, 21_000, 31_000][..],
            31_000,
        ),
        ("15s+jitter", &[0_u64, 15_002, 30_001, 45_003][..], 45_003),
    ] {
        let (start, mut idle_share) = (Instant::now(), FoundShare::default());
        let mut idle_updates = Vec::new();
        let said = logged(|| {
            for &ms in ticks_ms {
                if let Some(s) = idle_share.read(0, 64, start + Duration::from_millis(ms)) {
                    idle_updates.push((ms, s));
                }
            }
        });
        assert_eq!(
            idle_updates,
            vec![(expect_ms, 0.5)],
            "{label}: idle cadence must cap stale 1.0 to 0.5 after >= 30 s"
        );
        assert!(
            !said.contains(" WARN "),
            "{label}: idle cadence must not warn: {said}"
        );
    }

    let (start, mut stalled) = (Instant::now(), FoundShare::default());
    let said = logged(|| {
        assert_eq!(stalled.read(16, 64, start), None);
        assert_eq!(
            stalled.read(16, 64, start + Duration::from_secs(45)),
            Some(0.25)
        );
    });
    assert!(
        !said.contains(" WARN "),
        "a single stalled window spanning >= 30 s must not warn alone: {said}"
    );

    let (start, mut idle_stalled) = (Instant::now(), FoundShare::default());
    assert_eq!(idle_stalled.read(0, 64, start), None);
    assert_eq!(
        idle_stalled.read(0, 64, start + Duration::from_secs(45)),
        None,
        "a single idle window spanning >= 30 s must not cap stale 1.0 alone"
    );
}

#[test]
fn a_gateway_uses_local_at_sample_instead_of_current_load_after_completions() {
    let (engine, members) = finding(64);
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
        passing_to(engine, &members, 128).len(),
        128,
        "lone gateway with 32 local_at_sample against 32 reported must keep 1.0 after completions"
    );
}

#[test]
fn a_standalone_gateway_finding_share_logs_an_info_line_at_document_start() {
    let said = logged(|| {
        let _ = finding(64);
    });
    assert!(
        said.contains("finds its share from its workers' reported load"),
        "expected startup info line for finding_share, got: {said}"
    );
}

#[test]
fn a_found_share_below_one_recovers_when_peers_leave_under_16_in_flight() {
    let (engine, members) = finding(64);
    let start = Instant::now();
    feed_each(engine, [4, 4], &load_reports(64, 0), start, 5);
    assert_eq!(passing_to(engine, &members, 128).len(), 8, "1/16 of 128");

    feed_each(
        engine,
        [4, 4],
        &load_reports(4, 0),
        start + Duration::from_secs(6),
        5,
    );
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "after 15 peers leave, own == reported == 8 < 16 must recover to 1.0"
    );

    assert_eq!(
        window_end(2, 10),
        None,
        "light shared fleet under 16 must still never move down from 1.0"
    );
}

#[test]
fn a_failed_poll_with_no_current_ranks_does_not_close_a_window_or_shrink_share() {
    let (engine, members) = finding(64);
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
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "failed poll with zero contributing ranks must not close the window or quarter share"
    );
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
                idle.read(0, 64, start + Duration::from_secs(s)),
                None,
                "{kind}: 60 s stall must not cap idle share to 0.5 at {s} s"
            );
        }
        let last = ticks[3];
        assert_eq!(
            idle.read(0, 64, start + Duration::from_secs(last + 5)),
            None
        );
        assert_eq!(
            idle.read(0, 64, start + Duration::from_secs(last + 10)),
            None,
            "{kind}: stall duration must not count toward post-stall 30 s idle timer"
        );
        let mut capped = false;
        for d in [15_u64, 20, 25, 30, 35, 40] {
            if idle.read(0, 64, start + Duration::from_secs(last + d)) == Some(0.5) {
                capped = true;
                break;
            }
        }
        assert!(
            capped,
            "{kind}: healthy post-stall reads must still cap after 30 s"
        );

        let (start, mut low) = (Instant::now(), FoundShare::default());
        let said = logged(|| {
            for s in ticks.into_iter().chain([last + 5, last + 10]) {
                let _ = low.read(16, 64, start + Duration::from_secs(s));
            }
        });
        assert!(
            !said.contains(" WARN "),
            "{kind}: 60 s stall must not trigger the 30 s warning: {said}"
        );
    }
}

#[test]
fn a_rate_limit_only_auto_admission_keeps_request_path_reads_loads_off() {
    let document: crate::document::PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "rate_limits": [{ "shared": true, "requests_per_minute": 16, "mode": "enforce" }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid rate-limit-only spec");
    let catalog = StageRegistry::builtin().finding_share();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    assert!(
        !applied.needs().loads,
        "rate-limit-only round-robin must not claim decision-time needs.loads"
    );
    let engine = InProcess::new(applied);
    assert!(
        !engine.in_force().reads_loads,
        "rate-limit-only round-robin must keep request-path reads_loads false"
    );
}
