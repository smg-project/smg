//! A rate limit that a controller counts under `count-only` refuses no
//! request of the regular HTTP router: a limit by admission, and one by
//! tenant. The controller counts what the limit would refuse, and each
//! request is answered. The access-log record of a request behind the
//! budget names that budget, where the gateway's access log selects
//! `would_refuse`.

use tower_http::trace::MakeSpan as _;
use tracing::Instrument as _;
use tracing_subscriber::{filter::filter_fn, Layer as _};

use super::*;
use crate::{
    middleware::{logging::RequestSpan, AccessLogFields},
    observability::{
        log_format::{JsonLine, SpanFields},
        logging::test_support::{test_subscriber, Capture},
    },
};

/// The requests a minute that the cases' limit takes.
const BUDGET: u32 = 3;
/// The line a case writes under a request's span behind its answer: the
/// request's access-log record, as these cases read it
/// ([`would_refuse_of_each`]).
const RECORD: &str = "the request's record";
/// The requests its controller's own answers place in a case: two more
/// than [`BUDGET`] holds.
const ANSWERED: u64 = 5;

/// The stock single spec under one limit of its one admission
/// ([`placement::hold::limited_spec`]): [`BUDGET`] requests a minute by
/// `by`, under `count-only`.
fn counting_by(by: &str) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": by, "requests_per_minute": BUDGET, "mode": "count-only" }
    ]);
    placement::hold::limited_spec(document, limits)
}

/// Sends `/generate` requests of `caller` through `router` until its
/// controller's own answers have placed `wanted` of them, [`WITHIN`] at
/// most, and says how many it sent. `series` counts those placements
/// ([`counted_for_the_controller`]). Every request must be answered 200,
/// whoever decided it: a refusal fails the case.
///
/// A request whose answer came behind the wait is decided by the gateway's
/// own engine, which runs the same spec. The controller counts each ask
/// that it decides, in time or late. So its count of the requests it
/// decided stands between `wanted` and the requests sent.
///
/// Each request runs under a span of its own, made as the access-log layer
/// of a gateway that selects every field makes it ([`RequestSpan`]), and
/// its record is written under that span behind its answer ([`RECORD`]).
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
            let request = Request::new(());
            let span = RequestSpan(AccessLogFields::all()).make_span(&request);
            let status = generate_as(router, caller).instrument(span.clone()).await;
            span.in_scope(|| tracing::info!("{RECORD}"));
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

/// What the access-log record of each request sent so far says of
/// `would_refuse`, in the order sent: the lines of `capture` that are a
/// request's record ([`RECORD`]), each read in the gateway's JSON format
/// for that field of its span.
fn would_refuse_of_each(capture: &Capture) -> Vec<Option<String>> {
    let text = capture.text();
    let lines = text
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("a JSON line"));
    lines
        .filter(|line| line["message"] == RECORD)
        .map(|line| line["span"]["would_refuse"].as_str().map(str::to_owned))
        .collect()
}

/// A limit by `by` its controller counts under `count-only` refuses no
/// request of the regular HTTP router. The controller's spec takes
/// [`BUDGET`] requests a minute, under `count-only` ([`counting_by`]). The
/// case sends one caller's requests until the controller's own answers
/// have placed [`ANSWERED`] of them ([`generated_until_answered`]): each is
/// answered 200, and the worker is sent every one.
///
/// The controller's admin page tells what its limit counted
/// ([`limit_counted`]): each request the controller decided once, under
/// `passed` while the budget had room and under `would-refuse` behind it,
/// and none under `refused`. The budget refills evenly, one request in
/// twenty seconds, and the requests end inside twenty. So one at least of
/// the requests the controller's answers placed stands under
/// `would-refuse`.
///
/// Under a limit by tenant the caller is one tenant, and another tenant's
/// budget is its own. That tenant's requests follow, until the controller's
/// own answer has placed one: the page tells more under `passed` than
/// before, and none under `no-tenant`, since each ask stated its tenant.
///
/// The access-log record of a request behind the budget names the budget:
/// `requests_per_minute`, the name of the limit's field
/// ([`would_refuse_of_each`]). The controller's answer states the amount,
/// the gateway's placing call writes it in the cell the request lends, and
/// the request's maker hands its name to the request's span. The first
/// request found room, at its controller or at the gateway's own engine,
/// and its record says nothing. One at least of the requests that the
/// controller's answers placed found none, and its record names the budget.
/// A span opened around the placement of the regular HTTP router fails the
/// case: no record would name it.
async fn counted_and_refused_no_request(by: &str) {
    let capture = Capture::default();
    let records = tracing_subscriber::fmt::layer()
        .with_writer(capture.clone())
        .fmt_fields(SpanFields)
        .event_format(JsonLine::new())
        .with_filter(filter_fn(|read| {
            read.name() == "http_request" || read.target() == module_path!()
        }));
    let _subscriber = test_subscriber(records);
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
        let named = would_refuse_of_each(&capture);
        assert_eq!(u64::try_from(named.len()).ok(), Some(sent), "{named:?}");
        assert_eq!(named[0], None, "the first request found room");
        let named: Vec<&str> = named.iter().flatten().map(String::as_str).collect();
        assert!(!named.is_empty(), "a request behind the budget names it");
        assert!(
            named.iter().all(|budget| *budget == "requests_per_minute"),
            "{named:?}"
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

/// A limit by admission its controller counts under `count-only` refuses
/// no request of the regular HTTP router
/// ([`counted_and_refused_no_request`]).
#[tokio::test]
async fn a_limit_its_controller_counts_under_count_only_refuses_no_http_request() {
    Box::pin(counted_and_refused_no_request("admission")).await;
}

/// A limit by tenant its controller counts under `count-only` refuses no
/// request of the regular HTTP router, and counts each tenant in a budget
/// of its own ([`counted_and_refused_no_request`]).
#[tokio::test]
async fn a_limit_by_tenant_its_controller_counts_under_count_only_refuses_no_http_request() {
    Box::pin(counted_and_refused_no_request("tenant")).await;
}
