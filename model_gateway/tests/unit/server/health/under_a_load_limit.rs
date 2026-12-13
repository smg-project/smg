use std::{collections::HashMap, time::Duration};

use smg_grand_central::{document::AppliedSpec, engine::InProcess};
use smg_worker::load::state::{one_rank_load_reqs_only, TestFeed};
use tracing_test::traced_test;

use super::*;
use crate::server::{stages_of_the_count, ServerConfig};

/// A gateway whose engine's task runs over a load channel of its own.
struct Gateway {
    state: Arc<ProbeState>,
    registry: WorkerRegistry,
    feed: TestFeed,
    config: RouterConfig,
    task: JoinHandle<()>,
    _policies: Arc<PolicyRegistry>,
}

/// One admission with one load limit over `metric` and the gateway's own
/// sends, its reports stale past five seconds.
fn limited_by(config: &RouterConfig, metric: &str) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","view":{{"max_report_age_ms":5000}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"gate":{{"load_limits":{{"single":
                [{{"limit":4,"metrics":[{{"name":"{metric}"}},{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":1,"max":5}},
                    "queues":[{{"size":8,"timeout_ms":1000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"gate"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    let spec = config.hosted_policy(&document, &stages);
    spec.expect("the gateway's table takes the spec")
}

/// The gateway of `spec` over one ready worker, its engine's task past its
/// first step: the engine keeps the channel's first snapshot, which holds
/// no report.
async fn gateway_under(spec: AppliedSpec) -> Gateway {
    let config = regular_config();
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let policies = Arc::new(PolicyRegistry::of_config(&config));
    policies.set_engine(engine);
    let feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("a channel")));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    tokio::time::sleep(Duration::from_millis(1)).await;
    let state = ProbeState::following(InFlightRequestTracker::new(), None, Some(&policies));
    let registry = WorkerRegistry::new();
    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .expect("register a ready worker");
    Gateway {
        state,
        registry,
        feed,
        config,
        task,
        _policies: policies,
    }
}

impl Gateway {
    /// The answer of `/readiness` behind a recompute.
    async fn answer(&self) -> (StatusCode, serde_json::Value) {
        recompute(&self.state, &self.registry, &self.config);
        let response = self.state.readiness_response();
        (response.status(), json_of(response).await)
    }

    /// The monitor publishes a report of each worker of `urls`, and the
    /// engine's task keeps it.
    async fn report(&self, urls: &[&str]) {
        let report = |url: &&str| ((*url).to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0));
        let reports: HashMap<_, _> = urls.iter().map(report).collect();
        self.feed.publish(&reports);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_gateway_under_a_load_limit_is_not_ready_before_a_first_report_of_each_worker() {
    let gateway = gateway_under(limited_by(&regular_config(), "load.running")).await;
    let (status, body) = gateway.answer().await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["reason"], NO_FIRST_LOAD_REPORT, "{body}");
    assert_eq!(body["models"][0]["reason"], "no_load_report", "{body}");
    gateway.report(&["http://w1:8080"]).await;
    assert_eq!(gateway.answer().await.0, StatusCode::OK);
    gateway.task.abort();
}

/// A worker that joins a ready gateway counts no capacity until its first
/// report, and readiness does not wait for it.
#[tokio::test(start_paused = true)]
async fn a_worker_that_joins_a_ready_gateway_holds_no_readiness() {
    let gateway = gateway_under(limited_by(&regular_config(), "load.running")).await;
    gateway.report(&["http://w1:8080"]).await;
    assert_eq!(gateway.answer().await.0, StatusCode::OK);
    gateway
        .registry
        .register(http_worker("http://w2:8080", WorkerStatus::Ready))
        .expect("register a second worker");
    let (status, body) = gateway.answer().await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["models"][0]["ready"], true, "{body}");
    gateway.task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_on_the_gateways_own_sends_waits_for_no_report() {
    let gateway = gateway_under(limited_by(&regular_config(), "sent.tokens")).await;
    assert_eq!(gateway.answer().await.0, StatusCode::OK);
    gateway.task.abort();
}

/// A gateway that is not ready for want of a worker waits for no report
/// either, and holds its wait for the first worker that turns healthy.
#[tokio::test(start_paused = true)]
async fn the_wait_starts_with_the_first_healthy_worker() {
    let gateway = gateway_under(limited_by(&regular_config(), "load.running")).await;
    let id = gateway.registry.get_id_by_url("http://w1:8080");
    let id = id.expect("the worker");
    gateway
        .registry
        .transition_status(&id, WorkerStatus::NotReady);
    let (_, body) = gateway.answer().await;
    assert_eq!(body["reason"], "insufficient healthy workers", "{body}");
    gateway.registry.transition_status(&id, WorkerStatus::Ready);
    let (_, body) = gateway.answer().await;
    assert_eq!(body["reason"], NO_FIRST_LOAD_REPORT, "{body}");
    gateway.task.abort();
}

/// A worker whose runtime has no load read never reports: it holds
/// readiness for the report age of the spec, five seconds, and no longer.
#[traced_test]
#[tokio::test(start_paused = true)]
async fn a_worker_that_never_reports_holds_readiness_for_the_report_age_alone() {
    let gateway = gateway_under(limited_by(&regular_config(), "load.running")).await;
    assert_eq!(gateway.answer().await.0, StatusCode::SERVICE_UNAVAILABLE);
    tokio::time::sleep(Duration::from_millis(4_900)).await;
    let (_, body) = gateway.answer().await;
    assert_eq!(body["reason"], NO_FIRST_LOAD_REPORT, "{body}");
    assert!(!logs_contain("has not sent"));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(gateway.answer().await.0, StatusCode::OK);
    assert!(logs_contain(
        "a load limit reads a load report this worker has not sent"
    ));
    assert!(logs_contain("http://w1:8080"));
    gateway.task.abort();
}
