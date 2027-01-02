use std::{
    collections::HashMap,
    num::NonZeroU32,
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{load::state::one_rank_load, worker::WorkerLoadResponse};

use super::{admitting, pool, shared::passing_to, stock};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{
            lists::PublishedList,
            membership::tests::{handed, registry},
            task::tests::{publish_reports, url},
            InProcess,
        },
        DecisionEngine,
    },
    stages::registry::StageRegistry,
};

fn finding_with_catalog(
    limit: i32,
    catalog: &StageRegistry,
) -> (&'static InProcess, PublishedList) {
    let load_limits = json!({
        "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }]
    });
    let document = admitting(stock("round_robin"), 1, load_limits);
    let applied = AppliedSpec::validate_in(&document, catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let members = PublishedList::new(pool(2));
    (engine, members)
}

fn finding(limit: i32) -> (&'static InProcess, PublishedList) {
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    finding_with_catalog(limit, &catalog)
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

#[test]
fn a_single_standalone_gateway_keeps_full_share_and_logs_startup_info() {
    let mut engine_and_members = None;
    let said = logged(|| {
        engine_and_members = Some(finding(64));
    });
    let (engine, members) = engine_and_members.expect("built");
    assert!(
        said.contains("finds its share from its workers' reported load"),
        "expected startup info line for finding_share, got: {said}"
    );
    assert!(
        !engine.awaits_hosts(),
        "standalone host does not wait for a count"
    );
    feed_each(engine, [16, 16], &load_reports(16, 0), Instant::now(), 5);
    assert_eq!(passing_to(engine, &members, 128).len(), 128);
}

#[test]
fn standalone_fleets_of_2_4_8_and_16_gateways_enforce_their_inferred_share() {
    let start = Instant::now();
    for (gateways, own_per_worker, expected_pass) in [
        (2_usize, 16_usize, 64_usize),
        (4, 8, 32),
        (8, 4, 16),
        (16, 2, 8),
    ] {
        let (engine, members) = finding(64);
        feed_each(
            engine,
            [own_per_worker, own_per_worker],
            &load_reports(32, 0),
            start,
            5,
        );
        assert_eq!(
            passing_to(engine, &members, 128).len(),
            expected_pass,
            "{gateways} standalone gateways over 2x64 pool must pass {expected_pass}"
        );
    }

    // Live reload inherits the already-found share immediately without awaiting hosts.
    let catalog = StageRegistry::builtin().holding_requests().finding_share();
    let (engine, members) = finding_with_catalog(64, &catalog);
    feed_each(engine, [8, 8], &load_reports(32, 0), start, 5);
    let load_limits = json!({
        "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }]
    });
    let reloaded = admitting(stock("round_robin"), 2, load_limits);
    let next = AppliedSpec::validate_in(&reloaded, &catalog, &[]).expect("valid reload");
    engine.apply(next).expect("reload applies");
    assert!(
        !engine.awaits_hosts(),
        "reloaded standalone spec stays ready"
    );
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        32,
        "reloaded spec immediately inherits 0.25 found share"
    );
}

#[test]
fn skewed_7_to_1_standalone_gateways_enforce_their_exact_parts() {
    let start = Instant::now();
    let reports = load_reports(16, 0);

    let (busy, busy_members) = finding(64);
    feed_each(busy, [14, 14], &reports, start, 5);
    let busy_pass = passing_to(busy, &busy_members, 128).len();

    let (quiet, quiet_members) = finding(64);
    feed_each(quiet, [2, 2], &reports, start, 5);
    let quiet_pass = passing_to(quiet, &quiet_members, 128).len();

    assert_eq!(busy_pass, 112, "7/8 of 128");
    assert_eq!(quiet_pass, 16, "1/8 of 128");
    assert_eq!(busy_pass + quiet_pass, 128);
}

#[test]
fn cold_start_and_sub_threshold_traffic_keep_whole_share_and_stay_ready() {
    let (engine, members) = finding(64);
    assert!(!engine.awaits_hosts());
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "cold start takes whole"
    );

    let (single, single_members) = finding(64);
    feed_each(single, [4, 4], &load_reports(32, 0), Instant::now(), 0);
    assert_eq!(
        passing_to(single, &single_members, 128).len(),
        128,
        "a single snapshot does not move the enforced share"
    );

    let (quiet, quiet_members) = finding(64);
    feed_each(quiet, [1, 1], &load_reports(5, 0), Instant::now(), 5);
    assert_eq!(
        passing_to(quiet, &quiet_members, 128).len(),
        128,
        "mean reported 10 < 16 keeps whole share"
    );
}

#[test]
fn stating_hosts_and_plain_catalogs_are_unaffected_by_finding_share() {
    let plain = StageRegistry::builtin().holding_requests();
    let (engine, members) = finding_with_catalog(64, &plain);
    assert!(!engine.awaits_hosts());
    feed_each(engine, [8, 8], &load_reports(32, 0), Instant::now(), 5);
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "host without finding_share keeps whole share"
    );

    let counted = StageRegistry::builtin()
        .holding_requests()
        .stating_hosts()
        .finding_share();
    let (engine, members) = finding_with_catalog(64, &counted);
    assert!(
        engine.awaits_hosts(),
        "stating_hosts takes precedence over finding_share"
    );
    engine.set_hosts(NonZeroU32::new(2).expect("two"));
    feed_each(engine, [2, 2], &load_reports(32, 0), Instant::now(), 5);
    assert!(!engine.awaits_hosts());
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "stated count of 2 wins over 1/16 load ratio"
    );
}

#[tokio::test(start_paused = true)]
async fn a_single_gateway_serving_fanned_out_requests_keeps_whole_share() {
    let (engine, members) = finding(64);
    let reg = registry(2);
    for worker in reg.get_all() {
        (0..2).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));

    let guard = engine.hold_fan_out();
    let said = logged(|| {
        let base = tokio::time::Instant::now().into_std();
        for second in 0..=35 {
            publish_reports(engine, &load_reports(16, 0));
            engine.sweep(base + Duration::from_secs(second));
        }
    });
    tokio::time::advance(Duration::from_secs(36)).await;
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "lone gateway with 8x worker fan-out must keep whole share"
    );
    assert!(
        !said.contains(" WARN "),
        "fanned-out lone gateway must not emit shared-worker warning: {said}"
    );

    // Delayed reports sampled during fan-out must still be skipped across two full windows
    // (window 1 sees `moved`; window 2 at seconds 6..=12 proves timestamp interval overlap alone).
    let sampled_before_drop = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(1)).await;
    drop(guard);
    tokio::time::advance(Duration::from_secs(1)).await;
    let mut delayed = load_reports(16, 0);
    for resp in delayed.values_mut() {
        resp.sampled_at = Some(sampled_before_drop);
    }
    for _ in 0..=12 {
        publish_reports(engine, &delayed);
        engine.sweep(tokio::time::Instant::now().into_std());
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "delayed report sampled during fan-out must not lower share across multiple windows"
    );

    // Once clean reports sampled after drop arrive, normal multi-gateway estimation resumes.
    for worker in reg.get_all() {
        (0..6).for_each(|_| worker.increment_load());
    }
    for _ in 0..=12 {
        publish_reports(engine, &load_reports(16, 0));
        engine.sweep(tokio::time::Instant::now().into_std());
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "clean post-fan-out windows resume enforcing 0.5 share"
    );
}

#[tokio::test(start_paused = true)]
async fn a_fanned_out_window_still_raises_a_previously_lowered_share() {
    let (engine, members) = finding(64);
    let reg = registry(2);
    for worker in reg.get_all() {
        (0..8).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));

    for _ in 0..=5 {
        publish_reports(engine, &load_reports(32, 0));
        engine.sweep(tokio::time::Instant::now().into_std());
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        32,
        "4-gateway 0.25 share"
    );

    // Fleet scales in to 1 gateway while fan-out traffic runs: own == reported lifts back to 1.0.
    let _guard = engine.hold_fan_out();
    for worker in reg.get_all() {
        (0..8).for_each(|_| worker.increment_load());
    }
    for _ in 0..=6 {
        publish_reports(engine, &load_reports(16, 0));
        engine.sweep(tokio::time::Instant::now().into_std());
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "fanned-out window with own == reported must raise share back to whole"
    );
}

#[tokio::test(start_paused = true)]
async fn staggered_idle_and_pre_fan_out_ranks_do_not_block_post_fan_out_recovery() {
    let (engine, members) = finding(64);
    let reg = registry(2);
    for worker in reg.get_all() {
        (0..8).for_each(|_| worker.increment_load());
    }
    engine.set_registry(handed(&reg));

    let pre_fan_out = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(2)).await;

    // A fan-out wave runs and finishes at [t+2s, t+3s].
    let guard = engine.hold_fan_out();
    tokio::time::advance(Duration::from_secs(1)).await;
    let during_fan_out = tokio::time::Instant::now().into_std();
    drop(guard);
    tokio::time::advance(Duration::from_secs(2)).await;

    // Worker 0 has an idle rank sampled during fan-out (zero work) and a busy rank sampled before
    // the first guard existed; worker 1 has a fresh busy rank sampled after fan-out ended.
    for _ in 0..=12 {
        let fresh = tokio::time::Instant::now().into_std();
        let mut reports = HashMap::new();
        let mut w0 = one_rank_load(0, 0.0, 0.0);
        w0.dp_rank_count = 2;
        w0.loads[0].num_running_reqs = 0;
        w0.loads[0].sampled_at = Some(during_fan_out);
        let mut r1 = w0.loads[0].clone();
        r1.dp_rank = 1;
        r1.num_running_reqs = 16;
        r1.sampled_at = Some(pre_fan_out);
        w0.loads.push(r1);
        w0.sampled_at = Some(pre_fan_out);
        reports.insert(url(0), w0);

        let mut w1 = one_rank_load(0, 0.0, 0.0);
        w1.loads[0].num_running_reqs = 16;
        w1.loads[0].sampled_at = Some(fresh);
        w1.sampled_at = Some(fresh);
        reports.insert(url(1), w1);

        publish_reports(engine, &reports);
        engine.sweep(fresh);
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "idle rank and pre-fan-out busy rank must not suppress post-fan-out 0.5 estimation"
    );
}
