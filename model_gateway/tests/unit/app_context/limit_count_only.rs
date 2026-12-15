//! The controller counts requests over an admission or tenant limit as `would-refuse`
//! in `count-only` mode. The regular HTTP router still sends them to the worker.
//! A tenant limit gives each tenant a separate budget.

use super::*;

/// Requests per minute.
const BUDGET: u32 = 3;
/// Target controller placements, two over budget.
const ANSWERED: u64 = 5;

fn counting_by(by: &str) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": by, "requests_per_minute": BUDGET, "mode": "count-only" }
    ]);
    placement::hold::limited_spec(document, limits)
}

/// The gateway uses the same spec locally if the controller answers late. The selection
/// series counts controller placements, but `limit_counted` includes late decisions too.
/// The controller's decision count can therefore range from `wanted` to the number sent.
async fn generated_until_answered(
    router: &Router,
    series: &metrics_exporter_prometheus::PrometheusHandle,
    caller: Option<&RouteRequestMeta>,
    wanted: u64,
) -> u64 {
    let goal = counted_for_the_controller(series) + wanted;
    let mut sent = 0_u64;
    let all = async {
        while counted_for_the_controller(series) < goal {
            sent += 1;
            let status = generate_as(router, caller).await;
            assert_eq!(status, StatusCode::OK, "request {sent} is refused");
        }
    };
    let all = tokio::time::timeout(WITHIN, all).await;
    assert!(
        all.is_ok(),
        "its controller answers {wanted} requests: {sent} sent"
    );
    sent
}

/// The budget refills evenly at one request per 20 seconds. If the controller places
/// `ANSWERED` requests for one caller within `WITHIN`, at least one exceeds the budget.
async fn counted_and_refused_no_request(by: &str) {
    let spec = counting_by(by);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, reached) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (_app, router) = gateway_under_the_limit(address, &url).await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let series = recorder.handle();
        let acme = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let other = RouteRequestMeta::new(TenantKey::new("auth:other"));
        let by_tenant = by == "tenant";

        let caller = by_tenant.then_some(&acme);
        let mut sent = generated_until_answered(&router, &series, caller, ANSWERED).await;
        let passed = limit_counted(admin, "passed").await;
        let would = limit_counted(admin, "would-refuse").await;
        assert!(passed >= u64::from(BUDGET), "the budget's room: {passed}");
        assert!(
            would >= 1,
            "a request behind the budget is counted: {would}"
        );
        assert!(
            (ANSWERED..=sent).contains(&(passed + would)),
            "each request is counted once: {passed} and {would} of {sent} sent"
        );

        if by_tenant {
            sent += generated_until_answered(&router, &series, Some(&other), 1).await;
            let passed_since = limit_counted(admin, "passed").await;
            assert!(
                passed_since > passed,
                "another tenant's budget has room: {passed_since}"
            );
            let unstated = limit_counted(admin, "no-tenant").await;
            assert_eq!(unstated, 0, "each ask stated its tenant");
        }
        let refused = limit_counted(admin, "refused").await;
        assert_eq!(refused, 0, "none is refused");
        let reached = u64::try_from(reached.load(Ordering::SeqCst)).ok();
        assert_eq!(reached, Some(sent), "the worker was sent every request");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_limit_its_controller_counts_under_count_only_refuses_no_http_request() {
    Box::pin(counted_and_refused_no_request("admission")).await;
}

#[tokio::test]
async fn a_limit_by_tenant_its_controller_counts_under_count_only_refuses_no_http_request() {
    Box::pin(counted_and_refused_no_request("tenant")).await;
}
