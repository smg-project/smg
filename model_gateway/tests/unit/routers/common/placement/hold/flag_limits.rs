//! A gateway that runs the spec its flags mean judges overload by the load limits that spec writes
//! from the two overload thresholds.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

use axum::Router;
use openai_protocol::worker::WorkerLoadResponse;
use smg_worker::{
    load::{
        monitor::poll_group_once_for_test,
        state::{one_rank_load_reqs_only, TestFeed},
    },
    worker::WorkerGroupKey,
};

use super::{super::tests::registry_with, *};
use crate::{
    routers::common::{
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, snapshot::WorkerMonitor,
    },
    workflow::steps::local::test_support::serve_router,
};

fn flags_spec(shed: bool) -> PolicySpec {
    let config = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        worker_overload_stated: (true, true),
        worker_overload_shed: shed,
        ..RouterConfig::default()
    };
    config.policy_document_in_force().expect("the flags' spec")
}

fn reports(waiting: &[(&str, i32)]) -> HashMap<String, WorkerLoadResponse> {
    let report = |queued| one_rank_load_reqs_only(queued, 0.1, 100.0);
    let each = waiting
        .iter()
        .map(|&(url, queued)| (url.to_owned(), report(queued)));
    each.collect()
}

fn placed(registry: &WorkerRegistry, policies: &PolicyRegistry, asks: usize) -> Vec<String> {
    let placed = (0..asks).map(|_| ask(registry, policies, None));
    let urls = placed.map(|placed| placed.map(|placed| placed.worker().url().to_owned()));
    urls.collect::<Result<_, _>>().unwrap_or_default()
}

fn gateway(urls: &[&str], spec: &PolicySpec) -> (Arc<WorkerRegistry>, PolicyRegistry, TestFeed) {
    let workers: Vec<_> = urls
        .iter()
        .map(|url| (*url, WorkerType::Regular, None))
        .collect();
    let registry = Arc::new(pd_registry(&workers));
    let policies = engine_registry();
    let engine = engine_under(&registry, spec);
    policies.set_engine(engine);
    let feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("the feed's channel")));
    (registry, policies, feed)
}

fn usage(engine: &InProcess) -> Vec<(u32, f64, f64)> {
    let mut limits = Vec::new();
    engine.admission_load_limits(|row| limits.push((row.workers, row.used, row.ceiling)));
    limits
}

#[tokio::test(start_paused = true)]
async fn unserved_models_leave_no_lists_or_load_limits_behind() {
    for shed in [false, true] {
        let (registry, policies, feed) = gateway(&[], &flags_spec(shed));
        let empty = registry.get_routing_snapshot(MODEL);
        let before = Arc::weak_count(empty.pool(POOL));
        for model in [MODEL, MODEL, "another", MODEL, "another"] {
            let inputs = PlacementInputs::default();
            let miss = select_single(&registry, &policies, model, POOL, None, inputs, bulk)
                .expect_err("no worker serves the model");
            assert!(matches!(
                single_failure(&registry, model, POOL, None, miss),
                PlacementFailure::NoCandidates
            ));
        }
        assert_eq!(Arc::weak_count(empty.pool(POOL)), before);
        let engine = policies.engine().expect("the gateway's engine");
        assert!(usage(engine).is_empty());

        let worker = pd_registry(&[("http://w:1", WorkerType::Regular, None)]).get_all()[0].clone();
        registry
            .register(worker)
            .expect("a worker joins the empty pool");
        feed.publish(&reports(&[("http://w:1", 2)]));
        until("both limits count the new worker", || {
            ask(&registry, &policies, None).is_ok()
                && usage(engine) == [(1, 2.0, 8.0), (1, 100.0, 800.0)]
        })
        .await;
    }
}

#[tokio::test]
async fn a_fleet_with_no_load_endpoint_serves_under_the_shed_flag() {
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    for runtime in [
        RuntimeType::External,
        RuntimeType::Generic,
        RuntimeType::Unspecified,
    ] {
        let probed = [
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        ];
        let routes = |seen: Arc<AtomicBool>| {
            Router::new().fallback(move || async move {
                seen.store(true, Relaxed);
                StatusCode::NOT_FOUND
            })
        };
        let mut urls = [
            serve_router(routes(Arc::clone(&probed[0]))).await,
            serve_router(routes(Arc::clone(&probed[1]))).await,
        ];
        let workers = urls
            .each_ref()
            .map(|url| (url.as_str(), ConnectionMode::Http, runtime));
        let registry = Arc::new(registry_with(&workers));
        let policies = Arc::new(engine_registry());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            1,
            false,
            false,
        ));
        monitor.start_event_loop();
        poll_group_once_for_test(&monitor, &group, Duration::from_secs(10), Instant::now()).await;
        assert!(probed.iter().all(|seen| seen.load(Relaxed)), "{runtime:?}");
        let engine = engine_under(&registry, &flags_spec(true));
        policies.set_engine(engine);
        engine.set_loads(monitor.subscribe());
        let ask_http = || {
            select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                PlacementInputs::default(),
                bulk,
            )
        };
        until(
            "both workers stand on the monitor's starting records",
            || ask_http().is_ok() && usage(engine) == [(2, 0.0, 16.0), (2, 0.0, 1600.0)],
        )
        .await;
        let mut served: Vec<_> = (0..4)
            .map(|_| ask_http().expect("a placement").worker().url().to_owned())
            .collect();
        served.sort();
        served.dedup();
        urls.sort();
        assert_eq!(served, urls, "{runtime:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_worker_the_engine_holds_no_record_of_is_served_under_the_shed_flag() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(true));
    let mut picks = placed(&registry, &policies, 4);
    picks.sort();
    picks.dedup();
    assert_eq!(picks, ["http://w:1", "http://w:2"]);
    feed.publish(&reports(&[("http://w:1", 8)]));
    until(
        "w:1 left out at its limit beside w:2 with no record",
        || placed(&registry, &policies, 4) == ["http://w:2"; 4],
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn unstated_default_single_leaves_busy_worker_in_pick() {
    use smg_worker::load::state::LoadSnapshot;
    use tokio::sync::watch;

    let config = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let document = config.policy_document_in_force().expect("default spec");
    assert!(document.admissions.is_empty());
    let registry = Arc::new(pd_registry(&[
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ]));
    let loads = vec![
        ("http://w:1".into(), one_rank_load_reqs_only(12, 0.9, 100.0)),
        ("http://w:2".into(), one_rank_load_reqs_only(0, 0.1, 100.0)),
    ];
    let (_feed, rx) = watch::channel(LoadSnapshot::from_loads_for_test(loads));
    let spec = config
        .hosted_policy(&document, &config.stage_table(None))
        .expect("valid default spec");
    let members = Arc::clone(&registry);
    let data = WorkerData::of(members, Some(rx), None);
    let (engine, task) = InProcess::start(spec, data);
    let mut task = Box::pin(task);
    assert!(futures::poll!(&mut task).is_pending());
    let policies = engine_registry();
    policies.set_engine(engine);
    let mut picks = placed(&registry, &policies, 4);
    picks.sort();
    picks.dedup();
    assert_eq!(picks, ["http://w:1", "http://w:2"]);
}

#[tokio::test(start_paused = true)]
async fn each_flag_excludes_at_the_threshold_and_reopens_at_ninety_percent() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(false));
    let engine = policies.engine().expect("the gateway's engine");
    let publish = |(queued, usage)| {
        let mut loads = reports(&[("http://w:2", 0)]);
        loads.insert(
            "http://w:1".into(),
            one_rank_load_reqs_only(queued, usage, 100.0),
        );
        feed.publish(&loads);
    };
    publish((8, 0.1));
    until("w:1 left out at waiting limit", || {
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
    publish((7, 0.1));
    until("w:1 reopened at 7 <= 7.2", || {
        placed(&registry, &policies, 4).contains(&"http://w:1".to_owned())
    })
    .await;

    publish((0, 0.8));
    until("w:1 left out at KV limit", || {
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
    for (still_over, expected_used) in [(0.799, 899.0), (0.721, 821.0)] {
        publish((0, still_over));
        until("w:1 report above 90% read", || {
            usage(engine) == [(2, 0.0, 16.0), (2, expected_used, 1600.0)]
        })
        .await;
        assert_eq!(
            placed(&registry, &policies, 4),
            ["http://w:2"; 4],
            "w:1 stays overloaded at {still_over}"
        );
    }
    publish((0, 0.72));
    until("w:1 reopened at 90% of KV limit", || {
        placed(&registry, &policies, 4).contains(&"http://w:1".to_owned())
    })
    .await;

    let waiting_20 = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        worker_overload_waiting_requests: Some(20),
        ..RouterConfig::default()
    }
    .policy_document_in_force()
    .expect("custom waiting threshold spec");
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &waiting_20);
    let engine = policies.engine().expect("the gateway's engine");
    feed.publish(&reports(&[("http://w:1", 20), ("http://w:2", 0)]));
    until("w:1 left out at waiting 20", || {
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
    feed.publish(&reports(&[("http://w:1", 19), ("http://w:2", 0)]));
    until("w:1 report at 19 read", || {
        usage(engine) == [(2, 19.0, 40.0)]
    })
    .await;
    assert_eq!(
        placed(&registry, &policies, 4),
        ["http://w:2"; 4],
        "w:1 stays overloaded at 19 > 18"
    );
    feed.publish(&reports(&[("http://w:1", 18), ("http://w:2", 0)]));
    until("w:1 reopened at 90% of waiting 20", || {
        placed(&registry, &policies, 4).contains(&"http://w:1".to_owned())
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_joins_later_is_judged_by_the_flags_limits() {
    let (registry, policies, feed) = gateway(&["http://w:1"], &flags_spec(true));
    let engine = policies.engine().expect("the gateway's engine");
    feed.publish(&reports(&[("http://w:1", 0)]));
    until("w:1 counted", || {
        ask(&registry, &policies, None).is_ok()
            && usage(engine) == [(1, 0.0, 8.0), (1, 100.0, 800.0)]
    })
    .await;
    let joined = |url: &str| {
        let worker = pd_registry(&[(url, WorkerType::Regular, None)]).get_all()[0].clone();
        registry.register(worker).expect("the worker registers");
    };
    joined("http://w:2");
    // The monitor gives a worker that joins a starting record: it reads as
    // idle until its first report.
    feed.publish_with_starting(&reports(&[("http://w:1", 0)]), &["http://w:2"]);
    until("the joined w:2 placed on its starting record", || {
        let mut picked = placed(&registry, &policies, 4);
        picked.sort();
        picked.dedup();
        picked == ["http://w:1", "http://w:2"]
    })
    .await;
    feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 8)]));
    until("the joined w:2 left out", || {
        placed(&registry, &policies, 4) == ["http://w:1"; 4]
    })
    .await;

    registry.remove_by_url("http://w:2").expect("w:2 leaves");
    joined("http://w:2");
    feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 0)]));
    until("w:2 placed once under its limit", || {
        placed(&registry, &policies, 4).contains(&"http://w:2".to_owned())
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_flags_gateway_with_the_shed_flag_refuses_a_pool_over_everywhere() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(true));
    feed.publish(&reports(&[("http://w:1", 8), ("http://w:2", 9)]));
    let engine = policies.engine().expect("the gateway's engine");
    until("both queues counted", || {
        let _placement = ask(&registry, &policies, None);
        usage(engine) == [(2, 17.0, 16.0), (2, 200.0, 1600.0)]
    })
    .await;
    let miss = ask(&registry, &policies, None).expect_err("every worker is over");
    let refusal = match single_failure(&registry, MODEL, POOL, None, miss) {
        PlacementFailure::AllOverloaded(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&refusal),
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );
    let flagged = registry
        .get_all()
        .iter()
        .filter(|w| w.is_overloaded())
        .count();
    assert_eq!(flagged, 0, "no worker carries the old flag");

    feed.publish_with_starting(&reports(&[("http://w:2", 9)]), &["http://w:1"]);
    until("w:1 counts as idle beside the reporting w:2", || {
        usage(engine) == [(2, 9.0, 16.0), (2, 100.0, 1600.0)]
    })
    .await;
    assert_eq!(placed(&registry, &policies, 4), ["http://w:1"; 4]);

    feed.publish_with_starting(&reports(&[]), &["http://w:1", "http://w:2"]);
    until("both workers stand on their starting records", || {
        usage(engine) == [(2, 0.0, 16.0), (2, 0.0, 1600.0)]
    })
    .await;
    let mut picks = placed(&registry, &policies, 4);
    picks.sort();
    picks.dedup();
    assert_eq!(picks, ["http://w:1", "http://w:2"]);
}
