//! A rate limit by tenant that the controller's spec counts under
//! `count-only` refuses no gRPC request. The gateway states each request's
//! tenant with its ask, and the controller counts what that tenant's budget
//! would refuse.

use super::*;
use crate::app_context::worker_follower_tests::limit_counted;

/// The stock single spec under one limit of its one admission
/// ([`placement::hold::limited_spec`]): `amount` requests a minute for each
/// tenant, under `count-only`.
fn counting_each_tenant_to(amount: u32) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": "tenant", "requests_per_minute": amount, "mode": "count-only" }
    ]);
    placement::hold::limited_spec(document, limits)
}

/// A limit by tenant its controller counts under `count-only` refuses no
/// gRPC request. The controller's spec takes three requests a minute for
/// each tenant, under `count-only` ([`counting_each_tenant_to`]). The case
/// asks one tenant's requests until the controller's own answer has placed
/// two more than that budget holds ([`asked_until_answered`]): the stage
/// places every request and refuses none.
///
/// The controller's admin page tells what its limit counted
/// ([`limit_counted`]): each of the tenant's requests that the controller
/// decided once, under `passed` while the tenant's budget had room and
/// under `would-refuse` behind it. The budget refills evenly, one request
/// in twenty seconds, and the asks end inside twenty. So one at least of
/// the five requests the controller's answer placed stands under
/// `would-refuse`.
///
/// Another tenant's budget is its own. Its requests are asked behind those,
/// until the controller's own answer has placed one: the page tells more
/// under `passed` than before. It tells none under `refused`, and none
/// under `no-tenant`: each ask stated its tenant.
#[tokio::test]
async fn a_limit_by_tenant_its_controller_counts_under_count_only_refuses_no_grpc_request() {
    const BUDGET: u32 = 3;
    const ANSWERED: u64 = 5;
    let served = served_under(counting_each_tenant_to(BUDGET)).await;
    let (app, stage) = single_under(&served, "grpc://127.0.0.1:8443").await;

    let acme = || Asker::Tenant("auth:acme");
    let asked = asked_until_answered(&stage, &app, ANSWERED, acme).await;
    let passed = limit_counted(served.admin, "passed").await;
    let would = limit_counted(served.admin, "would-refuse").await;
    assert!(passed >= u64::from(BUDGET), "the budget's room: {passed}");
    assert!(
        would >= 1,
        "a request behind the budget is counted: {would}"
    );
    assert!(
        (ANSWERED..=asked).contains(&(passed + would)),
        "each request is counted once: {passed} and {would} of {asked} asked"
    );

    let other = || Asker::Tenant("auth:other");
    asked_until_answered(&stage, &app, 1, other).await;
    let passed_since = limit_counted(served.admin, "passed").await;
    assert!(
        passed_since > passed,
        "another tenant's budget has room: {passed_since}"
    );
    let refused = limit_counted(served.admin, "refused").await;
    assert_eq!(refused, 0, "none is refused");
    let unstated = limit_counted(served.admin, "no-tenant").await;
    assert_eq!(unstated, 0, "each ask stated its tenant");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}
