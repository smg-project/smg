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

#[tokio::test(start_paused = true)]
async fn sixty_five_disjoint_fan_out_intervals_preserve_overlap_across_staggered_windows() {
    let (engine, members) = finding(64);
    let reg = registry(2);
    let workers = reg.get_all();
    (0..4).for_each(|_| workers[0].increment_load());
    engine.set_registry(handed(&reg));

    let pre_fan_out = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(1)).await;

    let first = engine.hold_fan_out();
    tokio::time::advance(Duration::from_millis(50)).await;
    let during_first = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_millis(50)).await;
    drop(first);

    for _ in 0..64 {
        tokio::time::advance(Duration::from_millis(50)).await;
        let guard = engine.hold_fan_out();
        tokio::time::advance(Duration::from_millis(50)).await;
        drop(guard);
    }
    tokio::time::advance(Duration::from_secs(1)).await;

    for _ in 0..=12 {
        let fresh = tokio::time::Instant::now().into_std();
        let mut reports = HashMap::new();
        let mut w0 = one_rank_load(0, 0.0, 0.0);
        w0.loads[0].num_running_reqs = 16;
        w0.loads[0].sampled_at = Some(during_first);
        w0.sampled_at = Some(during_first);
        reports.insert(url(0), w0);

        let mut w1 = one_rank_load(0, 0.0, 0.0);
        w1.loads[0].num_running_reqs = 0;
        w1.loads[0].sampled_at = Some(fresh);
        w1.sampled_at = Some(fresh);
        reports.insert(url(1), w1);

        publish_reports(engine, &reports);
        engine.sweep(fresh);
        tokio::time::advance(Duration::from_secs(1)).await;
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "sample from the first of 65 disjoint fan-out intervals must stay protected across windows"
    );

    (0..4).for_each(|_| workers[0].increment_load());
    for _ in 0..=12 {
        let fresh = tokio::time::Instant::now().into_std();
        let mut reports = HashMap::new();
        let mut w0 = one_rank_load(0, 0.0, 0.0);
        w0.loads[0].num_running_reqs = 16;
        w0.loads[0].sampled_at = Some(pre_fan_out);
        w0.sampled_at = Some(pre_fan_out);
        reports.insert(url(0), w0);

        let mut w1 = one_rank_load(0, 0.0, 0.0);
        w1.loads[0].num_running_reqs = 0;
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
        "compacted history must keep pre-fan-out samples outside the covered range"
    );
}

#[tokio::test(start_paused = true)]
async fn http_poll_started_before_fan_out_and_received_during_it_keeps_whole_share() {
    use std::sync::Arc;

    use smg_worker::{
        identity::basic::{ConnectionMode, Worker, WorkerType},
        load::{
            monitor::poll_group_once_for_test,
            port::{LoadSink, PollMode, PolledMember, PolledRanks},
        },
        model_card::ModelCard,
        test_support::{no_health_check, BasicWorkerBuilder, WorkerMonitor, WorkerRegistry},
        worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerGroupKey, WorkerStatus},
    };
    use tokio::sync::Notify;

    use crate::engine::in_process::{membership::Members, task::tests::take_load_receiver};

    struct PollAllSink;
    impl LoadSink for PollAllSink {
        fn record(
            &self,
            _: &Arc<dyn Worker>,
            _: i32,
            _: &WorkerLoadResponse,
            _: Instant,
            _: Instant,
        ) {
        }
        fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
            PollMode::Poll
        }
        fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
            PolledRanks::default()
        }
        fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
            Vec::new()
        }
        fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}
        fn forget(&self, _: &Arc<dyn Worker>) {}
        fn reset(&self) {}
    }

    struct IdlePush;
    impl LoadRecord for IdlePush {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 0,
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

    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let h_arrived = Arc::clone(&arrived);
    let h_release = Arc::clone(&release);
    let app = axum::Router::new().route(
        "/loads",
        axum::routing::get(move || {
            let arrived = Arc::clone(&h_arrived);
            let release = Arc::clone(&h_release);
            async move {
                arrived.notify_one();
                release.notified().await;
                axum::Json(json!({
                    "dp_rank_count": 1,
                    "loads": [{"dp_rank": 0, "num_running_reqs": 16, "num_waiting_reqs": 0}]
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_url = format!("http://{}", listener.local_addr().unwrap());
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server aborted at the end of the test"
    )]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let reg = Arc::new(WorkerRegistry::new());
    let w0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&http_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .model(ModelCard::new("model-a"))
            .build(),
    );
    w0.set_status(WorkerStatus::Ready);
    (0..4).for_each(|_| w0.increment_load());
    let w1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:19901")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .model(ModelCard::new("model-b"))
            .build(),
    );
    w1.set_status(WorkerStatus::Ready);
    reg.register_or_replace(Arc::clone(&w0));
    reg.register_or_replace(Arc::clone(&w1));

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&reg),
        Arc::new(PollAllSink),
        60,
        false,
        false,
    ));
    let mut rx = monitor.subscribe();
    let (engine, members) = finding(64);
    engine.set_registry(Arc::clone(&reg) as Arc<dyn Members>);

    let group_key = WorkerGroupKey {
        model_id: "model-a".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };

    let poll_mon = Arc::clone(&monitor);
    let poll_key = group_key.clone();
    let poll_started = tokio::time::Instant::now().into_std();
    #[expect(
        clippy::disallowed_methods,
        reason = "drives one HTTP poll concurrently so fan-out starts mid-poll"
    )]
    let poll_task = tokio::spawn(async move {
        poll_group_once_for_test(&poll_mon, &poll_key, Duration::from_secs(10), poll_started).await;
    });
    arrived.notified().await;
    tokio::time::advance(Duration::from_millis(100)).await;
    let guard = engine.hold_fan_out();
    tokio::time::advance(Duration::from_millis(100)).await;
    release.notify_one();
    poll_task.await.unwrap();
    tokio::time::advance(Duration::from_millis(100)).await;
    drop(guard);

    for _ in 0..=12 {
        tokio::time::advance(Duration::from_secs(1)).await;
        let now = tokio::time::Instant::now().into_std();
        monitor.apply_pushed_load(&w1, 0, &IdlePush, now);
        monitor.flush_pushed_for_test();
        take_load_receiver(engine, &mut rx);
        engine.sweep(now);
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        128,
        "HTTP poll started before fan-out and answered during it must not lower share"
    );

    (0..4).for_each(|_| w0.increment_load());
    tokio::time::advance(Duration::from_secs(1)).await;
    release.notify_one();
    poll_group_once_for_test(
        &monitor,
        &group_key,
        Duration::from_secs(10),
        tokio::time::Instant::now().into_std(),
    )
    .await;
    tokio::time::advance(Duration::from_secs(1)).await;
    let late_guard = engine.hold_fan_out();
    tokio::time::advance(Duration::from_millis(100)).await;
    drop(late_guard);

    for _ in 0..=12 {
        tokio::time::advance(Duration::from_secs(1)).await;
        let now = tokio::time::Instant::now().into_std();
        monitor.apply_pushed_load(&w1, 0, &IdlePush, now);
        monitor.flush_pushed_for_test();
        take_load_receiver(engine, &mut rx);
        engine.sweep(now);
    }
    assert_eq!(
        passing_to(engine, &members, 128).len(),
        64,
        "HTTP poll completed before a later fan-out must still enforce 0.5 share"
    );
    server.abort();
}
