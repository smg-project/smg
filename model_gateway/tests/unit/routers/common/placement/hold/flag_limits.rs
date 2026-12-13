//! A gateway that runs the spec its flags mean judges overload by the load
//! limits that spec writes from the two overload thresholds. No worker
//! carries a threshold of its own here: each case's workers are built with
//! none, so a worker passed over is passed over by its role's limits.

use std::collections::HashMap;

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerLoadResponse},
};
use smg_worker::{
    identity::basic::ConnectionMode,
    load::state::{one_rank_load_reqs_only, TestFeed},
    worker::RuntimeType,
};

use super::*;
use crate::routers::{
    common::overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
    grpc::backend_client::BasicWorkerBuilder,
};

/// The spec of a gateway that sets only its overload flags, round robin
/// over its workers: the shed flag as `shed` says, the thresholds at their
/// defaults of 8 waiting requests and a KV usage of 0.8.
fn flags_spec(shed: bool) -> PolicySpec {
    polled_spec(shed, None)
}

/// [`flags_spec`] under a load poll of `poll_ms`, where given: a report
/// three polls old is stale.
fn polled_spec(shed: bool, poll_ms: Option<u64>) -> PolicySpec {
    let config = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        worker_overload_shed: shed,
        load_monitor_interval_ms: poll_ms,
        ..RouterConfig::default()
    };
    config.policy_document_in_force().expect("the flags' spec")
}

/// Each worker of `waiting` reporting that many waiting requests, under
/// the usage threshold.
fn reports(waiting: &[(&str, i32)]) -> HashMap<String, WorkerLoadResponse> {
    let report = |queued| one_rank_load_reqs_only(queued, 0.1, 100.0);
    let each = waiting
        .iter()
        .map(|&(url, queued)| (url.to_owned(), report(queued)));
    each.collect()
}

/// The workers of `asks` placements in a row, by address.
fn placed(registry: &WorkerRegistry, policies: &PolicyRegistry, asks: usize) -> Vec<String> {
    let placed = (0..asks).map(|_| ask(registry, policies, None));
    let urls = placed.map(|placed| placed.map(|placed| placed.worker().url().to_owned()));
    urls.collect::<Result<_, _>>().unwrap_or_default()
}

/// A gateway over `urls` under `spec`, its engine fed by the returned feed.
fn gateway(urls: &[&str], spec: &PolicySpec) -> (Arc<WorkerRegistry>, PolicyRegistry, TestFeed) {
    let workers: Vec<_> = urls
        .iter()
        .map(|url| (*url, WorkerType::Regular, None))
        .collect();
    let registry = Arc::new(pd_registry(&workers));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let engine = engine_under(&registry, spec);
    policies.set_engine(engine);
    let feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("the feed's channel")));
    (registry, policies, feed)
}

#[tokio::test]
async fn a_flags_gateway_passes_over_a_worker_at_its_waiting_threshold() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(false));
    feed.publish(&reports(&[("http://w:1", 8), ("http://w:2", 0)]));
    until("w:1 left out", || {
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
    feed.publish(&reports(&[("http://w:1", 7), ("http://w:2", 0)]));
    until("w:1 reopened under 90% of its limit", || {
        placed(&registry, &policies, 4).contains(&"http://w:1".to_owned())
    })
    .await;
}

/// A worker that joins after the spec took force is judged by its role's
/// limits, and so is one that leaves and comes back at its address.
#[tokio::test]
async fn a_worker_that_joins_later_is_judged_by_the_flags_limits() {
    let (registry, policies, feed) = gateway(&["http://w:1"], &flags_spec(false));
    let joined = |url: &str| {
        let worker = pd_registry(&[(url, WorkerType::Regular, None)]).get_all()[0].clone();
        registry.register(worker).expect("the worker registers");
    };
    joined("http://w:2");
    feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 8)]));
    until("the joined w:2 left out", || {
        placed(&registry, &policies, 4) == ["http://w:1"; 4]
    })
    .await;

    registry.remove_by_url("http://w:2").expect("w:2 leaves");
    joined("http://w:2");
    until("w:2 back and still left out", || {
        registry.get_by_url("http://w:2").is_some()
            && placed(&registry, &policies, 4) == ["http://w:1"; 4]
    })
    .await;
    feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 0)]));
    until("w:2 placed once under its limit", || {
        placed(&registry, &policies, 4).contains(&"http://w:2".to_owned())
    })
    .await;
}

/// With the shed flag, a pool whose every worker is over a threshold is
/// refused with the overload answer, by no worker's flag.
#[tokio::test]
async fn a_flags_gateway_with_the_shed_flag_refuses_a_pool_over_everywhere() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(true));
    feed.publish(&reports(&[("http://w:1", 8), ("http://w:2", 9)]));
    until("the pool refused", || {
        ask(&registry, &policies, None).is_err()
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
}

/// Workers of the `external` runtime serve no load report, and those of the
/// `generic` runtime (an engine that was not identified) may serve none: a
/// limit of reports alone does not judge them before their first report, so
/// under the shed flag their pool is served, not refused.
#[tokio::test]
async fn a_fleet_with_no_load_endpoint_serves_under_the_shed_flag() {
    for runtime in [RuntimeType::External, RuntimeType::Generic] {
        let registry = Arc::new(WorkerRegistry::new());
        for url in ["http://w:1", "http://w:2"] {
            let worker = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            registry
                .register(Arc::new(worker))
                .expect("worker registers");
        }
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_engine(engine_under(&registry, &flags_spec(true)));
        let mut served = placed(&registry, &policies, 4);
        served.sort();
        served.dedup();
        assert_eq!(served, ["http://w:1", "http://w:2"], "{runtime:?}");
    }
}

/// A worker of a runtime that reports load has no capacity until its first
/// report: a joiner takes nothing while a worker that reported has room.
#[tokio::test]
async fn a_joiner_has_no_capacity_until_its_first_report() {
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &flags_spec(false));
    feed.publish(&reports(&[("http://w:1", 0)]));
    until("w:2 unreported and left out", || {
        placed(&registry, &policies, 4) == ["http://w:1"; 4]
    })
    .await;
    feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 0)]));
    until("w:2 placed once it reports", || {
        placed(&registry, &policies, 4).contains(&"http://w:2".to_owned())
    })
    .await;
}

/// A worker whose last report is older than three load polls is
/// overloaded, and passed over while another reports.
#[tokio::test]
async fn a_worker_whose_report_went_stale_is_passed_over() {
    let spec = polled_spec(false, Some(100));
    let (registry, policies, feed) = gateway(&["http://w:1", "http://w:2"], &spec);
    // w:1 at its limit, then under it: the engine has read w:1's reports.
    feed.publish(&reports(&[("http://w:1", 8), ("http://w:2", 0)]));
    until("w:1 at its limit", || {
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
    until("w:1 placed under its limit", || {
        feed.publish(&reports(&[("http://w:1", 0), ("http://w:2", 0)]));
        placed(&registry, &policies, 4).contains(&"http://w:1".to_owned())
    })
    .await;
    until("w:1 stale and left out", || {
        feed.publish(&reports(&[("http://w:2", 0)]));
        placed(&registry, &policies, 4) == ["http://w:2"; 4]
    })
    .await;
}
