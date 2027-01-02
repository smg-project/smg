//! A request that an admission holds waits on its ticket and is asked again at its turn.

use axum::http::StatusCode;
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySpec},
    engine::{fingerprint, CacheIndexes, Members, WorkerData, ADMISSION, ADMISSION_CLOSED},
};

use super::{
    tests::{engine_registry, one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    engine_host::lent_trees::EngineCaches,
    middleware::{shutdown_notice::SERVER_SHUTTING_DOWN_CODE, test_support::json_of},
    routers::common::{place_request::callers::asking, retry::is_retryable_response},
};

mod queue_orders;

const POOL: RoutingPool = RoutingPool::GrpcPipelineRegular;

pub(crate) fn holding_spec(wait_ms: u32, pair: bool) -> PolicySpec {
    holding_spec_by(false, wait_ms, pair)
}

pub(crate) fn holding_spec_by(by_report: bool, wait_ms: u32, pair: bool) -> PolicySpec {
    let (pool, plan) = if pair {
        (
            "prefill",
            r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#,
        )
    } else {
        ("single", r#""profile":"p""#)
    };
    let used = if by_report {
        r#"{"name":"load.queued"},{"name":"sent.requests"}"#
    } else {
        r#"{"name":"sent.requests"}"#
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"{pool}":[{{"limit":1,"metrics":[{used}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":1,"timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// Pair spec capping prefill `candidate.in_flight` at `limit`, with `size` tickets up to 60 s.
pub(crate) fn in_flight_spec(limit: u32, size: u16) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy","not-overloaded"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"prefill":[{{"limit":{limit},
                    "metrics":[{{"name":"candidate.in_flight"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":{size},"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                "profile":{{"prefill":"p","decode":"p"}},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

pub(crate) fn limited_spec(mut document: PolicySpec, limits: serde_json::Value) -> PolicySpec {
    let limits = serde_json::json!({ "share": 1.0, "rate_limits": limits });
    let limits = serde_json::from_value(limits).expect("an admission");
    document.admissions.insert("batch".to_owned(), limits);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

pub(crate) fn holding_engine(
    registry: &Arc<WorkerRegistry>,
    wait_ms: u32,
    pair: bool,
) -> &'static InProcess {
    engine_under(registry, &holding_spec(wait_ms, pair))
}

/// A registry whose engine places by the document the gateway writes for `settings`.
pub(crate) fn placing_by(settings: &RouterConfig, registry: &WorkerRegistry) -> PolicyRegistry {
    let policies = PolicyRegistry::for_engine(
        settings.policy.clone(),
        settings.routing_key_override.clone(),
    );
    let document = settings.unreported().policy_document();
    let document = document.expect("the settings' document");
    tests::lending_engine_on(&policies, &document, registry);
    policies
}

pub(crate) fn engine_under(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
) -> &'static InProcess {
    started(registry, document, None)
}

pub(crate) fn lending_engine_under(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
    policies: &PolicyRegistry,
) -> &'static InProcess {
    started(registry, document, Some(policies))
}

/// `document`, checked over the gateway's own stages.
pub(crate) fn hosted(document: &PolicySpec) -> AppliedSpec {
    let config = RouterConfig::default();
    let spec = config.hosted_policy(document, &config.stage_table(None));
    spec.expect("the gateway's table takes the case's spec")
}

fn started(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
    lender: Option<&PolicyRegistry>,
) -> &'static InProcess {
    let spec = hosted(document);
    let caches = lender.map(|policies| {
        if spec.needs().sent_prefixes {
            policies.lend_trees(document, spec.block_size(), registry);
        }
        let caches = EngineCaches::of(None, policies.lent_cell(), false);
        let caches = caches.expect("the case's spec reads sent prefixes");
        Arc::new(caches) as Arc<dyn CacheIndexes>
    });
    let members = Arc::clone(registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, caches));
    #[expect(
        clippy::disallowed_methods,
        reason = "A case's engine: its task ends with the case's runtime"
    )]
    let _upkeep = tokio::spawn(task);
    engine
}

pub(crate) async fn until(what: &str, mut reached: impl FnMut() -> bool) {
    let waited = tokio::time::timeout(Duration::from_secs(20), async {
        while !reached() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    waited
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Sleeps until the paused clock stands `age` past the system clock's present, which stamps a
/// ticket's issue: a case's set-up leaves the paused clock behind that clock by the time it took.
async fn until_aged(age: Duration) {
    tokio::time::sleep_until((Instant::now() + age).into()).await;
}

fn holding(registry: &Arc<WorkerRegistry>, wait_ms: u32, pair: bool) -> PolicyRegistry {
    let policies = engine_registry();
    policies.set_engine(holding_engine(registry, wait_ms, pair));
    policies
}

fn single(wait_ms: u32) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = holding(&registry, wait_ms, false);
    (registry, policies)
}

fn bulk() -> Stated {
    Stated::nothing().of_caller(0, -100)
}

fn ask(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    ask_with(registry, policies, None, hold)
}

fn ask_pair(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: &PdPairIndex,
    hold: Option<&RequestHold>,
) -> Result<PlacedPair, Box<PairFailure>> {
    let inputs = PlacementInputs {
        hold,
        ..PlacementInputs::default()
    };
    select_pair(
        registry, policies, MODEL, pairs, None, None, inputs, bulk, None,
    )
}

fn held_behind(registry: &WorkerRegistry, policies: &PolicyRegistry) -> (Placed, Turning) {
    let first = ask(registry, policies, None).expect("the load limit has room");
    let hold = RequestHold::default();
    assert!(ask(registry, policies, Some(&hold)).is_err());
    assert!(
        hold.waits(),
        "the load limit is full: the request takes a ticket"
    );
    (first, turn(hold, policies).expect("the request waits"))
}

pub(crate) fn read(refusal: &Response) -> (StatusCode, &str, Option<&str>) {
    let ends = !is_retryable_response(refusal);
    assert!(ends, "the answer ends the retries");
    let hint = refusal.headers().get(RETRY_AFTER);
    let hint = hint.map(|sent| sent.to_str().expect("a number"));
    let code = error::extract_error_code_from_response(refusal);
    (refusal.status(), code, hint)
}

fn counted(policies: &PolicyRegistry, row: &str) -> Option<u64> {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let count = page.lines().find_map(|line| line.strip_prefix(row))?;
    Some(count.parse().expect("a count"))
}

fn judged(registry: &WorkerRegistry, miss: SingleMiss) -> Response {
    match single_failure(registry, MODEL, POOL, None, miss) {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    }
}

pub(crate) fn placed_or_limited(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
) -> Result<Placed, Box<Response>> {
    match select_single(registry, policies, MODEL, POOL, None, inputs, stated) {
        Ok(placed) => Ok(placed),
        Err(miss) => {
            let answer = judged(registry, miss);
            let (status, code, _) = read(&answer);
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(code, POLICY_RATE_LIMIT_CODE);
            Err(Box::new(answer))
        }
    }
}

pub(crate) async fn amount_with_no_room(refusal: Response) -> String {
    let body = json_of(refusal).await;
    let said = body["error"]["message"].as_str();
    let named = said.and_then(|said| said.rsplit_once("no room in its "));
    let (_, amount) = named.expect("the amount with no room");
    amount.to_owned()
}

#[tokio::test(start_paused = true)]
async fn a_held_request_waits_for_its_turn_and_is_placed_with_its_ticket() {
    let (registry, policies) = single(60_000);
    let (first, wait) = held_behind(&registry, &policies);
    drop(first);
    let hold = wait.await.expect("the turn comes");
    let left = hold.stated().expect("the ticket is stated").max_wait_micros;
    assert!((1..=60_000_000).contains(&left), "{left}");
    let placed = ask(&registry, &policies, Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its turn");
    let waits = turn(hold, &policies);
    assert!(waits.is_none(), "a placed request waits no more");
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_waits_for_its_turn_and_is_placed_with_its_ticket() {
    let registry = Arc::new(one_pair());
    let policies = holding(&registry, 60_000, true);
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| ask_pair(&registry, &policies, &pairs, hold);
    let first = ask(None).expect("the load limit has room");
    let hold = RequestHold::default();
    let failure = ask(Some(&hold)).err().expect("the load limit is full");
    assert!(hold.waits(), "the pair takes a ticket");
    let unjudged = matches!(failure.verdict, PlacementFailure::Unavailable);
    assert!(unjudged, "{failure:?}");
    assert_eq!(failure.role, WorkerRole::Single);
    let wait = turn(hold, &policies).expect("the pair waits");
    drop(first);
    let hold = wait.await.expect("the turn comes");
    assert!(ask(Some(&hold)).is_ok(), "the pair is placed at its turn");
}

#[tokio::test(start_paused = true)]
async fn a_wait_that_runs_out_answers_429_under_its_own_code() {
    let (registry, policies) = single(50);
    let (_first, wait) = held_behind(&registry, &policies);
    let refusal = wait.await.err().expect("no turn came");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_TIMEOUT_CODE, Some("3")));
}

#[tokio::test(start_paused = true)]
async fn a_full_hold_answers_429_under_its_own_code() {
    let (registry, policies) = single(60_000);
    let (_first, _wait) = held_behind(&registry, &policies);
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the hold is full");
    assert!(!hold.waits(), "a refusal is no ticket");
    let refusal = judged(&registry, miss);
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_FULL_CODE, Some("3")));
}

fn with_scheduler_refusal(wait_ms: u32, pair: bool) -> PolicySpec {
    let mut spec = serde_json::to_value(holding_spec(wait_ms, pair)).expect("a holding spec");
    spec["admissions"]["batch"]["scheduler"]["refusal"] =
        serde_json::json!({ "status": 502, "headers": { "x-busy": "queue" } });
    serde_json::from_value(spec).expect("a scheduler with a refusal block")
}

#[tokio::test(start_paused = true)]
async fn a_full_queue_and_a_timeout_use_the_schedulers_refusal_block() {
    let spec = with_scheduler_refusal(50, true);
    let registry = Arc::new(one_pair());
    let policies = engine_registry();
    policies.set_engine(engine_under(&registry, &spec));
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| ask_pair(&registry, &policies, &pairs, hold);
    let _first = ask(None).expect("one pair fits");
    let hold = RequestHold::default();
    assert!(ask(Some(&hold)).is_err());
    let wait = turn(hold, &policies).expect("the second pair waits");
    let full = ask(None).err().expect("the queue is full");
    let PlacementFailure::Refused(full) = full.verdict else {
        panic!("the third pair should be refused");
    };
    let late = wait.await.err().expect("the second pair times out");
    for (reply, code, message) in [
        (
            full,
            "policy_hold_full",
            "The hold this request would wait in is full",
        ),
        (
            late,
            "policy_hold_timeout",
            "The request waited its longest for a turn and got none",
        ),
    ] {
        assert_eq!(read(&reply), (StatusCode::BAD_GATEWAY, code, Some("3")));
        assert_eq!(reply.headers()["x-busy"], "queue");
        let body = json_of(reply).await;
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], code);
        assert_eq!(body["error"]["message"], message);
    }
}

#[tokio::test(start_paused = true)]
async fn the_close_answers_the_shutdowns_503_to_a_wait_and_behind_it() {
    let (registry, policies) = single_under(&with_scheduler_refusal(60_000, false));
    let (_first, wait) = held_behind(&registry, &policies);
    policies.engine().expect("an engine").close_admission();
    let down = StatusCode::SERVICE_UNAVAILABLE;
    let refusal = wait.await.err().expect("the step is closed");
    assert_eq!(read(&refusal), (down, SERVER_SHUTTING_DOWN_CODE, Some("3")));
    assert!(!refusal.headers().contains_key("x-busy"));
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the step is closed");
    assert!(!hold.waits(), "a refusal is no ticket");
    let refusal = judged(&registry, miss);
    assert_eq!(read(&refusal), (down, SERVER_SHUTTING_DOWN_CODE, Some("3")));
    assert!(!refusal.headers().contains_key("x-busy"));
}

#[tokio::test(start_paused = true)]
async fn a_ticket_no_hold_takes_is_given_up_at_once() {
    let (registry, policies) = single(60_000);
    let _first = ask(&registry, &policies, None).expect("the load limit has room");
    for _ in 0..2 {
        assert!(ask(&registry, &policies, None).is_err());
    }
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, Some(&hold)).is_err());
    assert!(hold.waits(), "no ticket stood on file ahead of this one");
}

const BAND_WAIT_MS: u32 = 50;

pub(crate) fn banded_spec(words: serde_json::Value) -> PolicySpec {
    let mut own = serde_json::json!({ "size": 2, "timeout_ms": 60_000 });
    for (word, value) in words.as_object().expect("a queue's words") {
        own[word.as_str()] = value.clone();
    }
    own["priority"] = serde_json::json!(-100);
    let mut under = serde_json::json!({ "priority": -101, "size": 2, "timeout_ms": 60_000 });
    if words["can_preempt"] == true {
        under["preemptible"] = "before_first_byte".into();
    }
    let over = serde_json::json!({
        "priority": 0,
        "size": 2,
        "timeout_ms": 60_000,
    });
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let scheduler = &mut text["admissions"]["batch"]["scheduler"];
    scheduler["size"] = 2.into();
    scheduler["queues"] = serde_json::json!([under, own, over]);
    serde_json::from_value(text).expect("a spec with a queue of its own for one band")
}

fn single_under(document: &PolicySpec) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = engine_registry();
    policies.set_engine(engine_under(&registry, document));
    (registry, policies)
}

fn banded(words: serde_json::Value) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&banded_spec(words))
}

fn caller(tenant: &str, band: i32) -> Stated {
    let tenant = match tenant {
        "" => 0,
        id => fingerprint(id.as_bytes()),
    };
    Stated::nothing().of_caller(tenant, band)
}

fn ask_as(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    (tenant, band): (&str, i32),
    hold: &RequestHold,
) -> Result<Placed, SingleMiss> {
    let inputs = PlacementInputs {
        hold: Some(hold),
        ..PlacementInputs::default()
    };
    let stated = move || caller(tenant, band);
    select_single(registry, policies, MODEL, POOL, None, inputs, stated)
}

fn ask_in_band_zero(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    hold: &RequestHold,
) -> Result<Placed, SingleMiss> {
    ask_as(registry, policies, ("", 0), hold)
}

#[tokio::test(start_paused = true)]
async fn a_bands_own_wait_refuses_its_ticket_while_another_bands_waits_on() {
    let words = serde_json::json!({ "timeout_ms": BAND_WAIT_MS });
    let (registry, policies) = banded(words);
    // Ticket deadlines use `std::time::Instant`, so bracket issuance on that clock.
    let before = Instant::now();
    let (first, own) = held_behind(&registry, &policies);
    let after = Instant::now();
    let other = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &other).is_err());
    let mut other = turn(other, &policies).expect("the band zero waits");
    let refusal = own.await.err().expect("no turn came");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_TIMEOUT_CODE, Some("3")));
    let ended = tokio::time::Instant::now().into_std();
    let band = Duration::from_millis(BAND_WAIT_MS.into());
    let at_its_time = ended >= before + band && ended < after + Duration::from_secs(1);
    assert!(
        at_its_time,
        "the band's own wait: {:?}",
        ended.saturating_duration_since(before)
    );
    let waits = futures::poll!(&mut other).is_pending();
    assert!(waits, "the other band's ticket still waits");
    drop(first);
    let hold = other.await.expect("the turn comes");
    let placed = ask_in_band_zero(&registry, &policies, &hold);
    assert!(placed.is_ok(), "the request is placed at its turn");
}

#[tokio::test(start_paused = true)]
async fn a_bands_own_cap_refuses_its_next_request_while_another_band_still_takes_a_ticket() {
    let (registry, policies) = banded(serde_json::json!({ "size": 1 }));
    let (_first, _own) = held_behind(&registry, &policies);
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the band's hold is full");
    assert!(!hold.waits(), "a refusal is no ticket");
    let refusal = judged(&registry, miss);
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_FULL_CODE, Some("3")));
    let other = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &other).is_err());
    assert!(other.waits(), "a band of another queue takes a ticket");
}

fn lowered() -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let mut text =
        serde_json::to_value(banded_spec(serde_json::json!({}))).expect("the spec's text");
    let lowest = &mut text["admissions"]["batch"]["scheduler"]["queues"][0];
    assert_eq!(lowest["priority"], -101, "the queue under the band");
    lowest["limit_percent"] = 50.into();
    let two =
        serde_json::json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    text["admissions"]["batch"]["load_limits"] = two;
    let document = serde_json::from_value(text).expect("a spec of two sends a worker");
    single_under(&document)
}

fn ask_under_the_queue(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    let inputs = PlacementInputs {
        hold,
        ..PlacementInputs::default()
    };
    let stated = || Stated::nothing().of_caller(0, -200);
    select_single(registry, policies, MODEL, POOL, None, inputs, stated)
}

#[tokio::test(start_paused = true)]
async fn a_queues_own_ceiling_holds_its_bands_while_a_band_over_it_is_placed() {
    let (registry, policies) = lowered();
    let ask_low = |hold: Option<&RequestHold>| ask_under_the_queue(&registry, &policies, hold);
    let first = ask_low(None).expect("under its band's part");
    let hold = RequestHold::default();
    let held = ask_low(Some(&hold)).is_err();
    assert!(held, "its band's part of the worker is one send");
    assert!(hold.waits(), "the request takes a ticket");
    let mut wait = turn(hold, &policies).expect("the request waits");
    let own = ask(&registry, &policies, None).expect("the reserve's send");
    drop(first);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waits = futures::poll!(&mut wait).is_pending();
    assert!(waits, "one send in flight holds the lower band's mark");
    drop(own);
    let hold = wait.await.expect("the turn comes");
    let placed = ask_low(Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its turn");
}

const BOUND_TENANT: &str = "auth:acme";

pub(crate) fn tenant_bound_spec(wait_ms: u32, tenant: &str, others: bool) -> PolicySpec {
    tenant_bound(&holding_spec(wait_ms, false), tenant, others)
}

fn tenant_bound(document: &PolicySpec, tenant: &str, others: bool) -> PolicySpec {
    let mut text = serde_json::to_value(document).expect("the spec's text");
    let highest = serde_json::json!({ "max_priority": 0 });
    text["tenants"][tenant] = highest.clone();
    if others {
        text["tenants"]["*"] = highest;
    }
    serde_json::from_value(text).expect("a spec with the section `tenants`")
}

fn cuts(policies: &PolicyRegistry) -> u64 {
    let row = "smg_policy_tenant_priority_cut_total ";
    counted(policies, row).expect("the family of the cuts")
}

fn ask_in_class(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    tenant: &str,
    class: &'static str,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    let headers = asking(class);
    let inputs = PlacementInputs {
        headers: Some(&headers),
        hold,
        ..PlacementInputs::default()
    };
    select_single(registry, policies, MODEL, POOL, None, inputs, || {
        caller(tenant, 0)
    })
}

#[tokio::test]
async fn the_built_spec_cuts_a_system_request_to_the_schedulers_interactive_cap() {
    for scheduler in [false, true] {
        let config = RouterConfig {
            grand_central: true,
            policy: PolicyConfig::RoundRobin,
            priority_scheduler_enabled: scheduler,
            priority_scheduler_default_max_class: "interactive".to_owned(),
            ..RouterConfig::default()
        };
        let spec = config
            .policy_document_in_force()
            .expect("the settings' spec");
        assert_eq!(spec.tenants["*"].max_priority, Some(100));
        let (registry, policies) = single_under(&spec);
        for (class, cut) in [("bulk", 0), ("interactive", 0), ("system", 1)] {
            let placed = ask_in_class(&registry, &policies, "", class, None);
            assert!(placed.is_ok(), "{class}, scheduler {scheduler}");
            assert_eq!(cuts(&policies), cut, "{class}, scheduler {scheduler}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_tenants_highest_band_holds_its_request_that_asks_for_a_higher_one() {
    let spec = tenant_bound_spec(60_000, BOUND_TENANT, false);
    let (registry, policies) = single_under(&spec);
    let hold = RequestHold::default();
    let ask = |tenant: &str, class, hold: &RequestHold| {
        ask_in_class(&registry, &policies, tenant, class, Some(hold))
    };
    let first = ask(BOUND_TENANT, "bulk", &hold);
    let _first = first.expect("the load limit has room");
    assert_eq!(cuts(&policies), 0, "a lower band is its request's own");

    let hold = RequestHold::default();
    let cut = ask(BOUND_TENANT, "interactive", &hold);
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the request takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");

    let other = RequestHold::default();
    let free = ask("auth:other", "interactive", &other);
    assert!(free.is_ok(), "another tenant's band is its own");
    assert!(!other.waits(), "no ticket is taken for it");
    assert_eq!(cuts(&policies), 1, "nothing of it is cut");
}

#[tokio::test(start_paused = true)]
async fn the_key_of_every_other_tenant_bounds_a_request_of_no_tenant() {
    let mut spec = tenant_bound_spec(60_000, BOUND_TENANT, true);
    spec.view.priority.default = 100;
    let (registry, policies) = single_under(&spec);
    let _first = ask(&registry, &policies, None).expect("the load limit has room");
    let hold = RequestHold::default();
    let cut = ask_in_class(&registry, &policies, "", "interactive", Some(&hold));
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the request takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");
}

#[tokio::test(start_paused = true)]
async fn a_request_read_before_a_reload_counts_against_the_star() {
    use crate::{
        routers::common::place_request::Callers,
        tenant::{RouteRequestMeta, TenantKey},
    };

    let config = RouterConfig::default();
    let old = config.hosted_policy(&holding_spec(60_000, false), &config.stage_table(None));
    let callers = Callers::default();
    callers.read_spec(&old.expect("the spec before the reload"));
    let meta = RouteRequestMeta::new(TenantKey::new(BOUND_TENANT));
    let stated = callers.states(Stated::nothing(), Some(&meta));
    assert_eq!(stated, Stated::nothing(), "the old spec reads no tenant");

    let (registry, policies) = single_under(&tenant_bound_spec(60_000, BOUND_TENANT, true));
    let _first = ask(&registry, &policies, None).expect("the load limit has room");
    let (hold, headers) = (RequestHold::default(), asking("interactive"));
    let inputs = PlacementInputs {
        headers: Some(&headers),
        hold: Some(&hold),
        ..PlacementInputs::default()
    };
    let placed = select_single(&registry, &policies, MODEL, POOL, None, inputs, || stated);
    assert!(
        placed.is_err(),
        "the cut band is one that the admission holds"
    );
    assert!(hold.waits(), "the request takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut to the star's cap is counted");
}

#[tokio::test(start_paused = true)]
async fn omitted_tenants_lets_interactive_and_system_pass_unheld_above_band_zero() {
    let mut spec = holding_spec(60_000, false);
    spec.tenants.clear();
    let (registry, policies) = single_under(&spec);
    let _first = ask(&registry, &policies, None).expect("the load limit has room");
    for class in ["interactive", "system"] {
        let hold = RequestHold::default();
        let placed = ask_in_class(&registry, &policies, "", class, Some(&hold));
        assert!(placed.is_ok(), "{class} stays above band 0 without tenants");
        assert!(!hold.waits(), "{class} takes no ticket");
    }
    assert_eq!(cuts(&policies), 0, "no priority cut when tenants omitted");
}

fn ask_pair_as(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: &PdPairIndex,
    (tenant, band): (&str, i32),
    hold: &RequestHold,
) -> Result<PlacedPair, Box<PairFailure>> {
    let inputs = PlacementInputs {
        hold: Some(hold),
        ..PlacementInputs::default()
    };
    let stated = move || caller(tenant, band);
    select_pair(
        registry, policies, MODEL, pairs, None, None, inputs, stated, None,
    )
}

#[tokio::test(start_paused = true)]
async fn a_tenants_highest_band_holds_its_pair_that_asks_for_a_higher_one() {
    let registry = Arc::new(one_pair());
    let spec = tenant_bound(&holding_spec(60_000, true), BOUND_TENANT, false);
    let policies = engine_registry();
    policies.set_engine(engine_under(&registry, &spec));
    let pairs = pairs_of(&registry, &policies);
    let ask = |tenant: &str, class, hold: &RequestHold| {
        let headers = asking(class);
        let inputs = PlacementInputs {
            headers: Some(&headers),
            hold: Some(hold),
            ..PlacementInputs::default()
        };
        let stated = || caller(tenant, 0);
        select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        )
    };
    let hold = RequestHold::default();
    let first = ask(BOUND_TENANT, "bulk", &hold);
    let _first = first.expect("the load limit has room");
    assert_eq!(cuts(&policies), 0, "a lower band is its pair's own");

    let hold = RequestHold::default();
    let cut = ask(BOUND_TENANT, "interactive", &hold);
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the pair takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");

    let other = RequestHold::default();
    let free = ask("auth:other", "interactive", &other);
    assert!(free.is_ok(), "another tenant's band is its own");
    assert!(!other.waits(), "no ticket is taken for it");
    assert_eq!(cuts(&policies), 1, "nothing of it is cut");
}

fn ended(policies: &PolicyRegistry, end: &str) -> u64 {
    let row = format!(
        r#"smg_policy_admission_tickets_total{{admission="batch",band="-100",end="{end}"}} "#
    );
    counted(policies, &row).unwrap_or(0)
}

#[tokio::test(start_paused = true)]
async fn a_starved_ticket_of_a_band_is_tried_first_past_its_threshold() {
    let words = serde_json::json!({ "starvation_threshold_ms": 10_000 });
    let (registry, policies) = banded(words);
    let (first, mut low) = held_behind(&registry, &policies);
    let high = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &high).is_err());
    let high = turn(high, &policies).expect("the band zero waits");
    drop(first);
    let hold = high.await.expect("the higher band's turn comes");
    let waits = futures::poll!(&mut low).is_pending();
    assert!(waits, "under its threshold the lower band waits");
    let placed = ask_in_band_zero(&registry, &policies, &hold);
    let placed = placed.expect("the higher band is placed at its turn");

    let next = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &next).is_err());
    let mut next = turn(next, &policies).expect("the band zero waits again");
    until_aged(Duration::from_secs(11)).await;
    drop(placed);
    let hold = low.await.expect("the starved ticket's turn comes");
    let waits = futures::poll!(&mut next).is_pending();
    assert!(waits, "the higher band's ticket still waits");
    let placed = ask(&registry, &policies, Some(&hold));
    assert!(placed.is_ok(), "the starved request is placed at its turn");
    assert_eq!(ended(&policies, "aged"), 1, "the ticket's end is aged");
    assert_eq!(ended(&policies, "turn"), 0, "and no turn");
}

static IDS: [u32; 8] = [0; 8];

fn ordered_spec(order: &str) -> PolicySpec {
    let words = serde_json::json!({
        "starvation_threshold_ms": 10_000,
        "order": order,
    });
    let mut text = serde_json::to_value(banded_spec(words)).expect("the spec's text");
    let sized =
        serde_json::json!({ "single": [{ "limit": 10, "metrics": [{ "name": "sent.tokens" }] }] });
    text["admissions"]["batch"]["load_limits"] = sized;
    serde_json::from_value(text).expect("a spec whose load limit reads tokens")
}

fn ordered(order: &str) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&ordered_spec(order))
}

fn ask_sized(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    size: usize,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    let inputs = PlacementInputs {
        tokens: Some(&IDS[..size]),
        hold,
        ..PlacementInputs::default()
    };
    select_single(registry, policies, MODEL, POOL, None, inputs, bulk)
}

fn small_behind_large(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) -> ([Placed; 2], [Turning; 2]) {
    let stays = ask_sized(registry, policies, 6, None).expect("an idle worker has room");
    let leaves = ask_sized(registry, policies, 4, None).expect("room at six tokens");
    let large = RequestHold::default();
    assert!(ask_sized(registry, policies, 8, Some(&large)).is_err());
    let large = turn(large, policies).expect("the large request waits");
    let small = RequestHold::default();
    assert!(ask_sized(registry, policies, 2, Some(&small)).is_err());
    let small = turn(small, policies).expect("the small request waits");
    ([stays, leaves], [large, small])
}

#[tokio::test(start_paused = true)]
async fn under_fifo_a_small_request_waits_behind_a_large_one() {
    let (registry, policies) = ordered("fifo");
    let ([_stays, leaves], [large, mut small]) = small_behind_large(&registry, &policies);
    drop(leaves);
    let hold = large.await.expect("the large request's turn comes");
    let placed = ask_sized(&registry, &policies, 8, Some(&hold));
    assert!(placed.is_ok(), "the large request is placed at its turn");
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "the small request waits behind the large one");
}

#[tokio::test(start_paused = true)]
async fn under_first_fit_a_small_request_passes_a_large_one_that_cannot_fit() {
    let (registry, policies) = ordered("first-fit");
    let ([_stays, leaves], [mut large, small]) = small_behind_large(&registry, &policies);
    drop(leaves);
    let hold = small
        .await
        .expect("four tokens are free for a request of two");
    let placed = ask_sized(&registry, &policies, 2, Some(&hold));
    assert!(placed.is_ok(), "the small request is placed at its turn");
    assert!(
        futures::poll!(&mut large).is_pending(),
        "eight tokens still do not fit"
    );
}

#[tokio::test(start_paused = true)]
async fn past_its_threshold_no_request_passes_a_large_one_under_first_fit() {
    let (registry, policies) = ordered("first-fit");
    let ([_stays, leaves], [large, mut small]) = small_behind_large(&registry, &policies);
    until_aged(Duration::from_secs(11)).await;
    drop(leaves);
    let hold = large.await.expect("the starved request's turn comes");
    let placed = ask_sized(&registry, &policies, 8, Some(&hold));
    assert!(placed.is_ok(), "the starved request is placed at its turn");
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "no request passes the starved one");
}

fn bounded_at_two(registry: &Arc<WorkerRegistry>, pair: bool) -> PolicyRegistry {
    let policies = one_wait_place();
    let mut text = serde_json::to_value(holding_spec(60_000, pair)).expect("the spec's text");
    text["admissions"]["batch"]["scheduler"]["queues"][0]["size"] = 2.into();
    let document: PolicySpec = serde_json::from_value(text).expect("a spec of two tickets");
    policies.set_engine(engine_under(registry, &document));
    policies
}

fn one_wait_place() -> PolicyRegistry {
    PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        max_concurrent_requests: 2,
        ..RouterConfig::default()
    })
}

#[tokio::test(start_paused = true)]
async fn the_gateway_wait_cap_uses_the_tickets_refusal_block_and_a_one_second_hint() {
    let (registry, policies) = single_under(&with_scheduler_refusal(60_000, false));
    let _first = ask(&registry, &policies, None).expect("one request fits");
    let bounded = one_wait_place();
    let _taken = bounded.wait_place().expect("one place").expect("bounded");
    for _ in 0..2 {
        let hold = RequestHold::default();
        assert!(ask(&registry, &policies, Some(&hold)).is_err());
        let wait = turn(hold, &bounded).expect("the engine issued a ticket");
        let reply = wait.await.err().expect("the gateway is full");
        assert_eq!(
            read(&reply),
            (StatusCode::BAD_GATEWAY, HOLD_FULL_CODE, Some("1"))
        );
        assert_eq!(reply.headers()["x-busy"], "queue");
        assert_eq!(json_of(reply).await["error"]["code"], HOLD_FULL_CODE);
    }
}

#[tokio::test(start_paused = true)]
async fn a_refusal_block_follows_the_same_ticket_across_turns() {
    let (registry, policies) = single_under(&with_scheduler_refusal(60_000, false));
    let (first, wait) = held_behind(&registry, &policies);
    drop(first);
    let hold = wait.await.expect("the turn comes");
    let engine = policies.engine().expect("an engine");
    let ticket = hold.stated().expect("the ticket is stated");
    RequestHold::keep(Some(&hold), engine, ticket, None, (None, false));
    let bounded = one_wait_place();
    let _taken = bounded.wait_place().expect("one place").expect("bounded");
    let again = turn(hold, &bounded).expect("the request waits again");
    let reply = again.await.err().expect("the gateway is full");
    assert_eq!(
        read(&reply),
        (StatusCode::BAD_GATEWAY, HOLD_FULL_CODE, Some("1"))
    );
    assert_eq!(reply.headers()["x-busy"], "queue");
}

#[tokio::test(start_paused = true)]
async fn a_new_ticket_replaces_the_refusal_block_of_the_last() {
    let (registry, policies) = single_under(&with_scheduler_refusal(60_000, false));
    let engine = policies.engine().expect("an engine");
    let (first, wait) = held_behind(&registry, &policies);
    drop(first);
    let earlier = wait.await.expect("the turn comes");
    let other = earlier.stated().expect("the ticket is stated");
    drop(earlier);
    let (first, wait) = held_behind(&registry, &policies);
    drop(first);
    let hold = wait.await.expect("the turn comes");
    let ticket = hold.stated().expect("the ticket is stated");
    assert_ne!(ticket.id, other.id, "each request has its own ticket");
    RequestHold::keep(Some(&hold), engine, other, None, (None, false));
    let bounded = one_wait_place();
    let _taken = bounded.wait_place().expect("one place").expect("bounded");
    let again = turn(hold, &bounded).expect("the request waits again");
    let reply = again.await.err().expect("the gateway is full");
    assert_eq!(
        read(&reply),
        (StatusCode::TOO_MANY_REQUESTS, HOLD_FULL_CODE, Some("1"))
    );
    assert!(reply.headers().get("x-busy").is_none());
}

#[tokio::test(start_paused = true)]
async fn a_standalone_gateway_bounds_held_and_returning_sized_turns_below_max_concurrent_requests()
{
    let sized_spec = |order: &str| -> PolicySpec {
        serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{
                            "limit": 10,
                            "metrics": [{ "name": "sent.tokens" }],
                            "reopen_at_percent": 100
                        }]
                    },
                    "scheduler": {
                        "size": 1,
                        "retry_after_s": { "min": 3, "max": 3 },
                        "queues": [{
                            "priority": -100,
                            "size": 1,
                            "timeout_ms": 60_000,
                            "order": order
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
        }))
        .expect("sized standalone spec")
    };

    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        max_concurrent_requests: 2,
        ..RouterConfig::default()
    });
    policies.set_engine(engine_under(&registry, &sized_spec("first-fit")));

    let stays = ask_sized(&registry, &policies, 2, None).expect("2 tokens fit");
    let leaves = ask_sized(&registry, &policies, 8, None).expect("8 tokens fill worker");

    let h1 = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 6, Some(&h1)).is_err());
    let wait1 = turn(h1, &policies).expect("r1 takes the sole standalone hold_room permit");
    drop(leaves);
    let h1 = wait1.await.expect("r1 gets its turn");

    let refill_inputs = PlacementInputs {
        tokens: Some(&IDS[..8]),
        ..PlacementInputs::default()
    };
    let refill = select_single(
        &registry,
        &policies,
        MODEL,
        POOL,
        None,
        refill_inputs,
        || caller("", 0),
    )
    .expect("priority 0 bypasses hold");
    let ahead = refill.ahead(None);
    let sent = refill.sent(ahead);
    drop(refill);

    let h2 = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 6, Some(&h2)).is_err());
    let mut wait2 = turn(h2, &policies).expect("r2 issued a ticket while r1 turn is out");
    let std::task::Poll::Ready(Err(refusal)) = futures::poll!(&mut wait2) else {
        panic!("standalone hold_room must refuse r2 while r1 keeps the 1/1 permit across its turn");
    };
    assert_eq!(
        read(&refusal),
        (StatusCode::TOO_MANY_REQUESTS, HOLD_FULL_CODE, Some("1"))
    );

    assert!(ask_sized(&registry, &policies, 6, Some(&h1)).is_err());
    assert!(
        h1.waits(),
        "r1 waits again on its original hold_room permit"
    );
    let mut wait1_again = turn(h1, &policies).expect("r1 reuses its existing permit");
    assert!(futures::poll!(&mut wait1_again).is_pending());

    drop(sent);
    let h1 = wait1_again.await.expect("r1 wakes after worker recovers");
    let placed = ask_sized(&registry, &policies, 6, Some(&h1)).expect("r1 places");
    assert!(
        turn(h1, &policies).is_none(),
        "placement frees hold_room permit"
    );
    drop((placed, stays));

    let policies3 = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        max_concurrent_requests: 3,
        ..RouterConfig::default()
    });
    policies3.set_engine(engine_under(&registry, &sized_spec("best-fit")));
    let stays = ask_sized(&registry, &policies3, 2, None).expect("2 tokens fit");
    let leaves = ask_sized(&registry, &policies3, 8, None).expect("8 tokens fill");
    let h1 = RequestHold::default();
    assert!(ask_sized(&registry, &policies3, 6, Some(&h1)).is_err());
    let wait1 = turn(h1, &policies3).expect("r1 takes permit 1/2");
    drop(leaves);
    let h1 = wait1.await.expect("r1 gets turn");
    let refill = select_single(
        &registry,
        &policies3,
        MODEL,
        POOL,
        None,
        refill_inputs,
        || caller("", 0),
    )
    .expect("priority 0 passes");
    let ahead = refill.ahead(None);
    let sent = refill.sent(ahead);
    drop(refill);

    let h2 = RequestHold::default();
    assert!(ask_sized(&registry, &policies3, 6, Some(&h2)).is_err());
    let mut wait2 = turn(h2, &policies3).expect("r2 fills queue and takes permit 2/2");
    assert!(futures::poll!(&mut wait2).is_pending());

    assert!(ask_sized(&registry, &policies3, 6, Some(&h1)).is_err());
    assert!(
        h1.waits(),
        "r1 waits past full size-1 queue while keeping its 1/2 hold_room permit"
    );
    let mut wait1_again = turn(h1, &policies3).expect("r1 waits again without 429");
    assert!(futures::poll!(&mut wait1_again).is_pending());
    drop(sent);
    let h1 = wait1_again.await.expect("r1 wakes on recovery");
    let p1 = ask_sized(&registry, &policies3, 6, Some(&h1)).expect("r1 places");
    assert!(turn(h1, &policies3).is_none());
    drop((p1, stays));
    let h2 = wait2.await.expect("r2 wakes after r1 frees room");
    let p2 = ask_sized(&registry, &policies3, 6, Some(&h2)).expect("r2 places");
    assert!(turn(h2, &policies3).is_none());
    drop(p2);
}

#[tokio::test(start_paused = true)]
async fn standalone_hold_room_rejection_unfiles_best_fit_ticket_without_scanning_workers() {
    use std::sync::atomic::AtomicUsize;

    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::test_support::count_worker_reads;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let reads = Arc::new(AtomicUsize::new(0));
    let registry = Arc::new(WorkerRegistry::new());
    for url in ["http://w:1", "http://w:2"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry
            .register(count_worker_reads(Arc::new(worker), Arc::clone(&reads)))
            .expect("worker registers");
    }

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 10, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100 },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }], "reopen_at_percent": 100 }
                    ]
                },
                "scheduler": {
                    "size": 3,
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [{
                        "priority": -100,
                        "size": 3,
                        "timeout_ms": 60_000,
                        "order": "best-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("best-fit spec");

    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        max_concurrent_requests: 4,
        ..RouterConfig::default()
    });
    policies.set_engine(engine_under(&registry, &spec));
    tokio::task::yield_now().await;

    let s0 = ask_sized(&registry, &policies, 6, None).expect("w0 6/10");
    let s1 = ask_sized(&registry, &policies, 6, None).expect("w1 6/10");
    let f0 = ask_sized(&registry, &policies, 4, None).expect("w0 10/10");
    let f1 = ask_sized(&registry, &policies, 4, None).expect("w1 10/10");

    let h_turn = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 4, Some(&h_turn)).is_err());
    let wait_turn = turn(h_turn, &policies).expect("t_turn takes permit 1/3");

    let h1 = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 8, Some(&h1)).is_err());
    let mut wait1 = turn(h1, &policies).expect("v1 takes permit 2/3");
    assert!(futures::poll!(&mut wait1).is_pending());

    let h2 = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 8, Some(&h2)).is_err());
    let mut wait2 = turn(h2, &policies).expect("v2 takes permit 3/3");
    assert!(futures::poll!(&mut wait2).is_pending());

    drop((f0, f1));
    let h_turn = wait_turn
        .await
        .expect("t_turn gets one of two open workers");

    let h3 = RequestHold::default();
    assert!(ask_sized(&registry, &policies, 8, Some(&h3)).is_err());
    assert!(h3.waits(), "engine files v3 into slot 3/3");
    reads.store(0, Ordering::SeqCst);

    let mut wait3 = turn(h3, &policies).expect("wait_place rejects v3 at 3/3 permits");
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "wait_place rejection must not synchronously scan workers via BestFit::next"
    );
    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    assert_eq!(
        counted(&policies, held_row),
        Some(2),
        "rejected local ticket must unfile immediately"
    );
    let std::task::Poll::Ready(Err(refusal)) = futures::poll!(&mut wait3) else {
        panic!("wait_place rejection must answer 429 policy_hold_full immediately");
    };
    assert_eq!(
        read(&refusal),
        (StatusCode::TOO_MANY_REQUESTS, HOLD_FULL_CODE, Some("1"))
    );

    reads.store(0, Ordering::SeqCst);
    for _ in 0..4 {
        if reads.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        reads.load(Ordering::SeqCst) > 0,
        "deferred sized wake must run on upkeep task"
    );

    drop((wait1, wait2, h_turn, s0, s1));
}

fn preempt_spec() -> PolicySpec {
    serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "size": 1,
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [
                        {
                            "priority": -100,
                            "size": 1,
                            "timeout_ms": 60_000,
                            "preemptible": "before_first_byte"
                        },
                        {
                            "size": 1,
                            "timeout_ms": 60_000,
                            "can_preempt": true
                        }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("preempt spec")
}

async fn assert_standalone_preemption_denied_put_back(victim_first: bool) {
    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        max_concurrent_requests: 2,
        ..RouterConfig::default()
    });
    policies.set_engine(engine_under(&registry, &preempt_spec()));

    watched(&policies, async {
        note_router_request("grpc", "regular", "grpc", MODEL, "/v1/completions");
        let relay = relay_slot().expect("watched relay slot");

        let victim_hold = RequestHold::default();
        let victim = select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: Some(&victim_hold),
                ..PlacementInputs::default()
            },
            bulk,
        )
        .expect("victim places on idle worker");
        assert!(turn(victim_hold, &policies).is_none());
        let wait = take_preemptible().expect("victim is preemptible");

        let mut arrival_hold = Some(RequestHold::default());
        assert!(select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: arrival_hold.as_ref(),
                ..PlacementInputs::default()
            },
            Stated::nothing,
        )
        .is_err());
        assert!(
            arrival_hold.as_ref().is_some_and(RequestHold::waits),
            "arrival takes a ticket and evicts victim"
        );

        let mut arrival_turn = if victim_first {
            None
        } else {
            let mut t =
                turn(arrival_hold.take().expect("arrival hold"), &policies).expect("arrival waits");
            assert!(
                futures::poll!(&mut t).is_pending(),
                "arrival waits on its hold_room permit"
            );
            Some(t)
        };

        let never = std::pin::pin!(async {
            panic!("watch_attempt must not poll work when victim is already evicted")
        });
        let victim_turning = watch_attempt(&policies, MODEL, POOL, Some(wait), never)
            .await
            .expect_err("evicted victim exits watch_attempt");
        drop(victim);

        if victim_first {
            let arrival_turn = arrival_turn.take().unwrap_or_else(|| {
                turn(arrival_hold.take().expect("arrival hold"), &policies)
                    .expect("arrival still waits after victim runs evict first")
            });
            let arrival_hold = arrival_turn
                .await
                .expect("arrival must receive its turn instead of 429 policy_hold_full");
            let placed_high = select_single(
                &registry,
                &policies,
                MODEL,
                POOL,
                None,
                PlacementInputs {
                    hold: Some(&arrival_hold),
                    ..PlacementInputs::default()
                },
                Stated::nothing,
            )
            .expect("arrival places once victim releases worker");
            assert!(turn(arrival_hold, &policies).is_none());
            drop(placed_high);
        }

        assert!(
            !relay.is_requeued(),
            "victim_first={victim_first}: denied put-back must settle relay as Preempted"
        );
        let Err(refusal) = victim_turning.await else {
            panic!("denied put-back must not requeue");
        };
        assert_eq!(
            read(&refusal),
            (StatusCode::SERVICE_UNAVAILABLE, PREEMPTED_CODE, Some("1")),
            "victim_first={victim_first}: denied put-back must answer 503 policy_preempted"
        );
        assert_eq!(
            refusal
                .headers()
                .get(HEADER_X_SMG_PREEMPTED)
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );

        if let Some(arrival_turn) = arrival_turn.take() {
            let arrival_hold = arrival_turn.await.expect("arrival must receive its turn");
            let placed_high = select_single(
                &registry,
                &policies,
                MODEL,
                POOL,
                None,
                PlacementInputs {
                    hold: Some(&arrival_hold),
                    ..PlacementInputs::default()
                },
                Stated::nothing,
            )
            .expect("arrival places once victim releases worker");
            assert!(turn(arrival_hold, &policies).is_none());
            drop(placed_high);
        }

        assert_eq!(counted(&policies, held_row), Some(0));
        assert!(
            policies.wait_place().expect("permit freed").is_some(),
            "standalone hold_room permit must return after placement"
        );
        Response::default()
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn standalone_preemption_reserves_arrival_hold_room_when_victim_runs_evict_first() {
    assert_standalone_preemption_denied_put_back(true).await;
}

#[tokio::test(start_paused = true)]
async fn standalone_preemption_denies_put_back_as_503_when_arrival_holds_only_permit() {
    assert_standalone_preemption_denied_put_back(false).await;

    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        max_concurrent_requests: 3,
        ..RouterConfig::default()
    });
    policies.set_engine(engine_under(&registry, &preempt_spec()));

    watched(&policies, async {
        note_router_request("grpc", "regular", "grpc", MODEL, "/v1/completions");
        let relay = relay_slot().expect("watched relay slot");

        let victim_hold = RequestHold::default();
        let victim = select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: Some(&victim_hold),
                ..PlacementInputs::default()
            },
            bulk,
        )
        .expect("victim places on idle worker");
        assert!(turn(victim_hold, &policies).is_none());
        let wait = take_preemptible().expect("victim is preemptible");

        let arrival_hold = RequestHold::default();
        assert!(select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: Some(&arrival_hold),
                ..PlacementInputs::default()
            },
            Stated::nothing,
        )
        .is_err());

        let never = std::pin::pin!(async {
            panic!("watch_attempt must not poll work when victim is already evicted")
        });
        let victim_turning = watch_attempt(&policies, MODEL, POOL, Some(wait), never)
            .await
            .expect_err("evicted victim requeues with second permit");
        assert!(
            relay.is_requeued(),
            "put-back with a free permit must settle relay as Requeued"
        );
        drop(victim);

        let arrival_hold = turn(arrival_hold, &policies)
            .expect("arrival waits")
            .await
            .expect("arrival wakes");
        let placed_high = select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: Some(&arrival_hold),
                ..PlacementInputs::default()
            },
            Stated::nothing,
        )
        .expect("arrival places");
        assert!(turn(arrival_hold, &policies).is_none());
        drop(placed_high);

        let requeued_hold = victim_turning
            .await
            .expect("requeued victim wakes once arrival finishes");
        let placed_victim = select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            PlacementInputs {
                hold: Some(&requeued_hold),
                ..PlacementInputs::default()
            },
            bulk,
        )
        .expect("requeued victim places");
        assert!(turn(requeued_hold, &policies).is_none());
        drop(placed_victim);
        assert_eq!(counted(&policies, held_row), Some(0));
        Response::default()
    })
    .await;
}

fn held_once(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Turning {
    let hold = RequestHold::default();
    assert!(ask(registry, policies, Some(&hold)).is_err());
    assert!(hold.waits(), "the engine issues a ticket");
    turn(hold, policies).expect("the request is held")
}

async fn one_too_many(registry: &WorkerRegistry, policies: &PolicyRegistry) {
    let std::task::Poll::Ready(Err(refusal)) = futures::poll!(held_once(registry, policies)) else {
        panic!("one held request too many is refused at once");
    };
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_FULL_CODE, Some("1")));
}

#[tokio::test(start_paused = true)]
async fn a_gateway_under_a_controller_keeps_fewer_held_requests_than_its_bound_in_flight() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = bounded_at_two(&registry, false);
    let (first, wait) = held_behind(&registry, &policies);
    for _ in 0..2 {
        one_too_many(&registry, &policies).await;
    }
    drop(first);
    let hold = wait.await.expect("the turn comes");
    one_too_many(&registry, &policies).await;
    let placed = ask(&registry, &policies, Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its turn");
    let waits = turn(hold, &policies);
    assert!(waits.is_none(), "a placed request waits no more");
    let mut next = held_once(&registry, &policies);
    let waits = futures::poll!(&mut next).is_pending();
    assert!(waits, "a placement frees the place");
    drop(next);
    let mut again = held_once(&registry, &policies);
    let waits = futures::poll!(&mut again).is_pending();
    assert!(waits, "a client that leaves frees the place");
}

#[tokio::test(start_paused = true)]
async fn a_request_held_again_waits_on_the_place_it_took() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = bounded_at_two(&registry, false);
    let (first, wait) = held_behind(&registry, &policies);
    drop(first);
    let hold = wait.await.expect("the turn comes");
    let mut between = held_once(&registry, &policies);
    drop(futures::poll!(&mut between));
    let ticket = hold.stated().expect("the ticket is stated");
    let engine = policies.engine().expect("an engine");
    RequestHold::keep(Some(&hold), engine, ticket, None, (None, false));
    assert!(hold.waits(), "the request is held again");
    let mut again = turn(hold, &policies).expect("the request waits again");
    if let std::task::Poll::Ready(Err(refusal)) = futures::poll!(&mut again) {
        let code = read(&refusal).1;
        assert_ne!(code, HOLD_FULL_CODE, "a later wait reads the room again");
    }
    drop(between);
}

#[tokio::test(start_paused = true)]
async fn a_pair_that_is_placed_holds_no_place() {
    let registry = Arc::new(one_pair());
    let policies = bounded_at_two(&registry, true);
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| ask_pair(&registry, &policies, &pairs, hold);
    let first = ask(None).expect("the load limit has room");
    let hold = RequestHold::default();
    assert!(ask(Some(&hold)).is_err(), "the load limit is full");
    let wait = turn(hold, &policies).expect("the pair waits");
    drop(first);
    let hold = wait.await.expect("the turn comes");
    let placed = ask(Some(&hold));
    assert!(placed.is_ok(), "the pair is placed at its turn");
    let waits = turn(hold, &policies);
    assert!(waits.is_none(), "a placed pair waits no more");
    let next = RequestHold::default();
    assert!(
        ask(Some(&next)).is_err(),
        "the first pair keeps the load limit"
    );
    let mut next = turn(next, &policies).expect("the next pair is held");
    let waits = futures::poll!(&mut next).is_pending();
    assert!(waits, "a pair that is placed holds no place");
}

#[test]
fn a_pair_the_hold_refused_is_answered_for_no_side() {
    let registry = one_pair();
    let policies = engine_registry();
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let shed = |reason: ShedReason, name: &'static str| Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: 5,
        side: None,
    };
    let full = StatusCode::TOO_MANY_REQUESTS;
    let down = StatusCode::SERVICE_UNAVAILABLE;
    for (refused, status, code) in [
        (shed(ShedReason::FlowLimit, ADMISSION), full, HOLD_FULL_CODE),
        (
            shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED),
            down,
            SERVER_SHUTTING_DOWN_CODE,
        ),
    ] {
        let PairFailure { role, verdict } = *pair_unplaced(
            &registry, &policies, MODEL, &pairs, None, &inputs, &refused, None, None, None,
        );
        assert_eq!(role, WorkerRole::Single);
        let PlacementFailure::Refused(answer) = verdict else {
            panic!("{verdict:?}");
        };
        assert_eq!(read(&answer), (status, code, Some("5")));
    }
}

fn later_spec() -> PolicySpec {
    let mut document = holding_spec(60_000, true);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let batch = document.admissions.get_mut("batch");
    let limits = &mut batch.expect("the spec's admission").load_limits;
    let listed = limits.remove("prefill").expect("the prefill role");
    limits.insert("decode".to_owned(), listed);
    document
}

#[tokio::test(start_paused = true)]
async fn a_decode_call_that_takes_no_decode_keeps_the_pairs_part_on_its_line() {
    let registry = Arc::new(one_pair());
    let policies = engine_registry();
    policies.set_engine(engine_under(&registry, &later_spec()));
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| ask_pair(&registry, &policies, &pairs, hold);
    let first = ask(None).expect("the load limit has room");
    drop(first.prefill.guard(None));
    let ahead = first.decode.ahead(None);
    let nobody = |_: &dyn Worker| false;
    let inputs = PlacementInputs {
        candidate_filter: Some(&nobody),
        ..PlacementInputs::default()
    };
    let again = || pairs_of(&registry, &policies);
    let (moved, ahead) = decode_again(
        &registry,
        &policies,
        MODEL,
        &again,
        None,
        inputs,
        &first.decode,
        ahead,
        false,
    );
    assert!(moved.is_none(), "the first decision's decode stands");

    let hold = RequestHold::default();
    assert!(
        ask(Some(&hold)).is_err(),
        "the pair's part fills the load limit"
    );
    assert!(hold.waits(), "the next pair takes a ticket");
    let mut wait = turn(hold, &policies).expect("the next pair waits");
    // Let the engine's upkeep (each second) read the load limit again with the call's send ended.
    tokio::time::sleep(Duration::from_secs(5)).await;
    let waits = futures::poll!(&mut wait).is_pending();
    assert!(waits, "the pair's part holds the load limit");
    drop((ahead, first));
    let hold = wait.await.expect("the turn comes");
    let placed = ask(Some(&hold));
    assert!(placed.is_ok(), "the next pair is placed at its turn");
}

fn logging_at_a_share(registry: &Arc<WorkerRegistry>) -> PolicyRegistry {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{"share":0.5,
            "load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":10,"max":30},
                "queues":[{"priority":-1,"size":500,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let policies = engine_registry();
    policies.set_engine(engine_under(registry, &document));
    policies
}

fn logged(policies: &PolicyRegistry) -> [u64; 2] {
    ["passed", "held"].map(|result| {
        let row = format!(
            r#"smg_policy_admission_requests_total{{admission="batch",band="-100",result="{result}"}} "#
        );
        counted(policies, &row).unwrap_or(0)
    })
}

#[tokio::test]
async fn an_admission_at_a_share_books_a_request_until_its_send() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = logging_at_a_share(&registry);
    let place = || ask(&registry, &policies, None);
    let unsent = [place().expect("1"), place().expect("2")];
    assert!(place().is_err(), "third request holds");
    assert!(place().is_err(), "fourth request holds");
    assert_eq!(
        logged(&policies),
        [2, 2],
        "two parts bring the worker to this host's half ahead of a send"
    );
    drop(unsent);
    let next = place().expect("room reopened");
    assert_eq!(
        logged(&policies),
        [3, 2],
        "a request given up books its part no more"
    );
    drop(next);
}

fn keeping_spec() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"inflight_cap":65535,
                              "rule_placed":"untold"}},
        "admissions":{"batch":{
            "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":0,"size":1,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch",
            "sessions":"sticky"}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

fn ask_with(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    headers: Option<&HeaderMap>,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    let inputs = PlacementInputs {
        headers,
        hold,
        ..PlacementInputs::default()
    };
    select_single(registry, policies, MODEL, POOL, None, inputs, bulk)
}

fn pinned_then_kept(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    key: &str,
) -> [(Placed, WorkerLoadGuard); 2] {
    let mut keyed = HeaderMap::new();
    keyed.insert("x-talk", key.parse().expect("a header value"));
    let first = ask_with(registry, policies, Some(&keyed), None).expect("the worker has room");
    let first_sent = first.guard(None);
    let kept = ask_with(registry, policies, Some(&keyed), None);
    let kept = kept.expect("the key's pin places its next request");
    let kept_sent = kept.guard(None);
    [(first, first_sent), (kept, kept_sent)]
}

#[tokio::test]
async fn a_request_a_sessions_rule_kept_from_the_profile_fills_its_admissions_line() {
    let (registry, policies) = single_under(&keeping_spec());
    let _sent = pinned_then_kept(&registry, &policies, "a");
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, Some(&hold)).is_err());
    assert!(hold.waits(), "the kept request's send is counted");
}

#[tokio::test(start_paused = true)]
async fn a_request_a_sessions_rule_kept_from_the_profile_leaves_its_line_at_its_end() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = engine_registry();
    let engine = engine_under(&registry, &keeping_spec());
    policies.set_engine(engine);
    // The engine's task takes the channel and reads the registry at its first run, ahead of the
    // case's first request.
    let _feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("the feed's channel")));
    tokio::task::yield_now().await;
    let lines = || {
        let mut lines = Vec::new();
        engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
        lines
    };

    let [_first, (_kept, kept_sent)] = pinned_then_kept(&registry, &policies, "a");
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, Some(&hold)).is_err());
    let wait = turn(hold, &policies).expect("the worker is at its limit: the request waits");

    drop(kept_sent);
    let turned = tokio::time::timeout(Duration::from_secs(5), wait).await;
    let hold = turned.expect("the kept request's end opens room");
    let hold = hold.expect("the turn comes");
    // The turn came at request end; advance virtual time until upkeep updates the scrape gauge.
    for _ in 0..20 {
        if lines() == [(1.0, 2.0)] {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(
        lines(),
        [(1.0, 2.0)],
        "the first request's send alone: a turn puts nothing on a worker"
    );
    assert!(
        ask(&registry, &policies, Some(&hold)).is_ok(),
        "the request is placed at its turn"
    );
}

#[path = "hold/put_out.rs"]
mod put_out;

#[path = "hold/flag_limits.rs"]
mod flag_limits;
