//! A route's hold for an admission of the policy spec, over the gateway's
//! own engine. A request that an admission holds waits on its ticket and
//! is asked again at its turn. Timeouts and full queues default to 429.
//! The scheduler can change their status and headers. Shutdown still returns 503.
//! Every ticket here is the engine's own: its spec holds the bands up to
//! zero behind one load limit of one send a worker.
//!
//! A pair's case asks its decode again behind its prefill, behind a load limit
//! on its decodes: a call that takes no decode leaves the pair's part on
//! that load limit.
//!
//! One case is of an admission under `count-only` at a share. The gateway's
//! table takes its spec, no request waits, and a request that passes is
//! booked until its send.
//!
//! The last two cases stand a load limit beside a sessions rule that keeps its
//! picks from the profile. The load limit counts the send of a request the rule
//! kept. In the second that send leaves the load limit at its request's end,
//! with no report of a worker.
//!
//! Four cases are of a band's own words, a queue of the scheduler's
//! `queues`. The band's longest wait refuses its ticket while another
//! band's ticket waits on. The band's cap refuses its next request while
//! another band still takes a ticket. The queue's reserve holds the bands
//! under it at their part of a worker's room, while its own band is placed
//! into the reserve. Past the band's threshold its starved ticket takes
//! the next room ahead of a higher band's ticket.
//!
//! A spec built from the routing settings cuts a `system` request to the
//! scheduler's `interactive` cap. Three more cases follow a tenant's cap
//! through admission. The engine cuts the band the header asks for before
//! the admission decides whether the request waits. The key `"*"` bounds
//! a request of no tenant too, and a pair's band is cut as a single
//! request's is.
//!
//! Three cases are of a band's queue order, under a load limit that reads
//! a worker's tokens. Room opens for a small request alone, behind a large
//! one of its band. Under `fifo` it waits, and under `first-fit` it is
//! placed while the large one waits. Past the queue's threshold no request
//! passes the large one. The orders that choose among the tickets that fit
//! have their cases in a file of their own ([`queue_orders`]).
//!
//! Twelve helpers serve the cases of other modules too. [`holding_spec`]
//! and [`holding_spec_by`] write a spec that holds, [`banded_spec`] gives
//! one band of such a spec its own words, [`tenant_bound_spec`] holds one
//! tenant of it to the band zero, and [`limited_spec`] puts an admission's
//! limits into a spec. [`holding_engine`] starts an engine under a spec
//! that holds, and [`engine_under`] starts one under a case's own spec.
//! [`lending_engine_under`] starts that one with the trees of the prompts
//! its gateway sent. [`read`] reads a refusal, [`placed_or_limited`] asks
//! a single route's placement step under a limit, [`amount_with_no_room`]
//! reads the amount that a limit's 429 names, and [`until`] waits for a
//! step of another task.

use axum::http::StatusCode;
use smg_grand_central::{
    document::{DecodePick, PolicySpec},
    engine::{fingerprint, CacheIndexes, Members, WorkerData, ADMISSION, ADMISSION_CLOSED},
};

use super::{
    tests::{one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    middleware::{shutdown_notice::SERVER_SHUTTING_DOWN_CODE, test_support::json_of},
    policies::EngineCaches,
    routers::common::{place_request::callers::asking, retry::is_retryable_response},
};

mod queue_orders;

/// The pool of the single cases' one worker.
const POOL: RoutingPool = RoutingPool::GrpcPipelineRegular;

/// A spec that holds. The admission `batch` holds every band up to zero
/// behind one load limit of one send a worker: a pair's load limit reads
/// its prefill workers. So it holds a request that states no band too, as a
/// route's case sends one. Every tenant may ask for `interactive` (100)
/// and pass the hold. It keeps one ticket, waits `wait_ms` at the
/// longest and hints three seconds. A case under a controller's address
/// runs this spec too.
pub(crate) fn holding_spec(wait_ms: u32, pair: bool) -> PolicySpec {
    holding_spec_by(false, wait_ms, pair)
}

/// [`holding_spec`], whose load limit reads a worker's queue beside its sends
/// where `by_report` says so, under an age limit of its reports. Where no
/// report comes such a load limit stands crossed: a request it holds gets no
/// turn.
pub(crate) fn holding_spec_by(by_report: bool, wait_ms: u32, pair: bool) -> PolicySpec {
    let (pool, plan) = if pair {
        (
            "prefill",
            r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#,
        )
    } else {
        ("single", r#""profile":"p""#)
    };
    let (view, used) = if by_report {
        (
            r#""view":{"max_report_age_ms":15000},"#,
            r#"{"name":"load.queued"},{"name":"sent.requests"}"#,
        )
    } else {
        ("", r#"{"name":"sent.requests"}"#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{view}
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"{pool}":[{{"limit":1,"metrics":[{used}]}}]}},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":1,"timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// `document` with `limits` on its first binding under `batch`. A share of 1
/// gives the gateway the full budget even before the first host count.
pub(crate) fn limited_spec(mut document: PolicySpec, limits: serde_json::Value) -> PolicySpec {
    let limits = serde_json::json!({ "share": 1.0, "rate_limits": limits });
    let limits = serde_json::from_value(limits).expect("an admission");
    document.admissions.insert("batch".to_owned(), limits);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

/// The engine of a gateway over `registry` under a spec that holds
/// ([`holding_spec`]), as the gateway's start runs one: checked over the
/// gateway's own table, with the engine's task on the case's runtime, so a
/// turn comes at its upkeep.
pub(crate) fn holding_engine(
    registry: &Arc<WorkerRegistry>,
    wait_ms: u32,
    pair: bool,
) -> &'static InProcess {
    engine_under(registry, &holding_spec(wait_ms, pair))
}

/// The engine of a gateway over `registry` under `document`, as
/// [`holding_engine`] starts one.
pub(crate) fn engine_under(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
) -> &'static InProcess {
    started(registry, document, None)
}

/// [`engine_under`], lent the trees of the prompts this process sent, as
/// the gateway's start lends them (`AppContext::engine_caches`):
/// `policies` keeps them where `document` reads the prefixes sent to each
/// worker.
pub(crate) fn lending_engine_under(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
    policies: &PolicyRegistry,
) -> &'static InProcess {
    started(registry, document, Some(policies))
}

/// An engine over `registry` under `document`, checked over the gateway's
/// own table, with its task on the case's runtime. Where a `lender` is
/// named, the engine is lent what that registry keeps.
fn started(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
    lender: Option<&PolicyRegistry>,
) -> &'static InProcess {
    let config = RouterConfig::default();
    let spec = config.hosted_policy(document, &config.stage_table(None));
    let spec = spec.expect("the gateway's table takes the case's spec");
    let caches = lender.map(|policies| {
        if spec.needs().sent_prefixes {
            policies.lend_trees(document, spec.block_size(), registry);
        }
        // No later spec: a case's registry holds no maker of one. A spec
        // that reads no sent prefixes lends no tree: the case fails here.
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

/// Waits until `reached` holds, or panics with `what` once twenty seconds
/// have passed: far more than a busy machine needs for a step of another
/// task.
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

/// The policies of a gateway over `registry` whose engine holds
/// ([`holding_engine`]).
fn holding(registry: &Arc<WorkerRegistry>, wait_ms: u32, pair: bool) -> PolicyRegistry {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(holding_engine(registry, wait_ms, pair));
    policies
}

/// A gateway's one regular worker, and its policies under such a spec.
fn single(wait_ms: u32) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = holding(&registry, wait_ms, false);
    (registry, policies)
}

/// A request of the band -100, which the admission holds.
fn bulk() -> Stated {
    Stated::nothing().of_caller(0, -100)
}

/// One ask of the gateway's engine for such a request, with `hold` lent.
fn ask(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    hold: Option<&RequestHold>,
) -> Result<Placed, SingleMiss> {
    ask_with(registry, policies, None, hold)
}

/// One ask of the gateway's engine for a pair of that band, with `hold`
/// lent.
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

/// The wait of a request the engine holds behind the worker's one send:
/// the placement that took the send, and the wait the route awaits.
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

/// The status, the code and the retry hint of a refusal of the spec, which
/// ends the gateway's own retries.
pub(crate) fn read(refusal: &Response) -> (StatusCode, &str, Option<&str>) {
    let ends = !is_retryable_response(refusal);
    assert!(ends, "the answer ends the retries");
    let hint = refusal.headers().get(RETRY_AFTER);
    let hint = hint.map(|sent| sent.to_str().expect("a number"));
    let code = error::extract_error_code_from_response(refusal);
    (refusal.status(), code, hint)
}

/// The count that the engine's page of series writes behind `row`: a
/// series with its labels, and the space ahead of its count. `None` where
/// the page holds no such row.
fn counted(policies: &PolicyRegistry, row: &str) -> Option<u64> {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let count = page.lines().find_map(|line| line.strip_prefix(row))?;
    Some(count.parse().expect("a count"))
}

/// The answer the single judge gives a miss over the cases' worker.
fn judged(registry: &WorkerRegistry, miss: SingleMiss) -> Response {
    match single_failure(registry, MODEL, POOL, None, miss) {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    }
}

/// What a single route's placement step makes of one request over the
/// regular gRPC pool of `registry`, under a spec whose admission states a
/// rate limit in `enforce`: its placement, or the limit's own 429. That
/// answer is read once here ([`read`]): its status, the limit's code, and
/// the end of the gateway's own retries.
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

/// The amount that a limit's 429 names as the one with no room, by the
/// word that the limit's series labels it by.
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

/// A pair that an admission holds waits as a single request does. Its ask
/// leaves the ticket in the route's hold and is judged by nobody, and the
/// pair is placed at its turn, with the ticket.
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

/// A ticket whose longest wait passes ahead of its turn is refused: its
/// route answers 429 under the wait's own code, with the admission's retry
/// hint.
#[tokio::test(start_paused = true)]
async fn a_wait_that_runs_out_answers_429_under_its_own_code() {
    let (registry, policies) = single(50);
    let (_first, wait) = held_behind(&registry, &policies);
    let refusal = wait.await.err().expect("no turn came");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_TIMEOUT_CODE, Some("3")));
}

/// The admission keeps one ticket. A request that would take a second is
/// refused by the engine's typed word: every route answers 429 under the
/// hold's own code, with the hint, and the request's hold keeps nothing.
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
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

/// The close of the step, a shutdown's first act, ends a wait: the route
/// answers the shutdown's 503 with the hint. A request that would take a
/// ticket behind the close is refused by the engine's typed word, and
/// answered the same.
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

/// A ticket that no hold takes is given up where the answer is read: a
/// route that lends no hold leaves none on file. So the admission's one
/// ticket is free for the next request, which is held and not refused.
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

/// The longest wait that the cases' queue of one band states for its band,
/// in milliseconds.
const BAND_WAIT_MS: u32 = 50;

/// [`holding_spec`] for a single request, for a minute and on two tickets,
/// with a queue of its own for one band. That queue names the band -100
/// and states `words`, a queue's words as a spec writes them, over two
/// tickets and a minute. The bands under it and the bands over it up to
/// zero wait in a queue each, on two tickets and for a minute. The queues
/// are laid into the spec's text and the text is read back, so a build
/// that does not know a word refuses the spec here.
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

/// A gateway's one regular worker, and its policies under `document`.
fn single_under(document: &PolicySpec) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(&registry, document));
    (registry, policies)
}

/// [`single_under`] the spec of [`banded_spec`] with `words`.
fn banded(words: serde_json::Value) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&banded_spec(words))
}

/// What a request of the tenant `tenant` states in the band `band`. An
/// empty `tenant` states none.
fn caller(tenant: &str, band: i32) -> Stated {
    let tenant = match tenant {
        "" => 0,
        id => fingerprint(id.as_bytes()),
    };
    Stated::nothing().of_caller(tenant, band)
}

/// One ask of the gateway's engine for a request of the tenant `tenant`
/// that states the band `band` ([`caller`]), with `hold` lent.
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

/// [`ask_as`] for a request that states no tenant and no band, the band
/// zero.
fn ask_in_band_zero(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    hold: &RequestHold,
) -> Result<Placed, SingleMiss> {
    ask_as(registry, policies, ("", 0), hold)
}

/// A band's own longest wait refuses its ticket while another band's
/// ticket waits on. The admission holds every band up to zero for a
/// minute, and its queue of the band -100 alone gives it a twentieth of
/// a second. A request of that band and one of the band zero each take a
/// ticket. The first one's route answers 429 under the wait's own code,
/// with the admission's hint, at that queue's time. The other still waits,
/// and it is placed once room opens.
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

/// A band's own cap refuses its next request while another band still
/// takes a ticket. The admission keeps two tickets, and its queue of the
/// band -100 alone keeps one. A request of that band takes it. The
/// next one of that band is refused by the engine's typed word: its route
/// answers 429 under the hold's own code, with the admission's hint, and
/// its hold keeps nothing. The band zero's request comes behind that
/// refusal, so that queue's cap alone refused: its own queue has room,
/// and it still takes a ticket.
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

/// A gateway's one regular worker, and its policies under [`banded_spec`]
/// whose queue reserves half of a worker's room under every load limit.
/// The spec's one load limit takes two sends a worker here. The bands
/// under the queue's band -100 read one of them, and that band reads both.
fn reserving() -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let words = serde_json::json!({ "reserved_share": 0.5 });
    let mut text = serde_json::to_value(banded_spec(words)).expect("the spec's text");
    let two =
        serde_json::json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    text["admissions"]["batch"]["load_limits"] = two;
    let document = serde_json::from_value(text).expect("a spec of two sends a worker");
    single_under(&document)
}

/// One ask of the gateway's engine for a request of the band -200, which
/// lies under the queue's band, with `hold` lent.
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
async fn a_bands_reserve_holds_the_bands_under_it_while_its_own_band_is_placed() {
    let (registry, policies) = reserving();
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

/// The tenant that the cases' `tenants` holds to the band zero.
const BOUND_TENANT: &str = "auth:acme";

/// [`holding_spec`] for a single request, with `wait_ms` as its longest
/// wait, whose `tenants` holds `tenant` to the band zero ([`tenant_bound`]).
pub(crate) fn tenant_bound_spec(wait_ms: u32, tenant: &str, others: bool) -> PolicySpec {
    tenant_bound(&holding_spec(wait_ms, false), tenant, others)
}

/// `document` whose `tenants` holds `tenant` to the band zero. Where
/// `others` says so, the key `"*"` holds every other tenant to it too, and
/// a request of no tenant with them. The section is laid into the spec's
/// text and the text is read back, so a build that does not know the
/// section refuses the spec here.
fn tenant_bound(document: &PolicySpec, tenant: &str, others: bool) -> PolicySpec {
    let mut text = serde_json::to_value(document).expect("the spec's text");
    let highest = serde_json::json!({ "max_priority": 0 });
    text["tenants"][tenant] = highest.clone();
    if others {
        text["tenants"]["*"] = highest;
    }
    serde_json::from_value(text).expect("a spec with the section `tenants`")
}

/// The engine's count of the requests whose band it cut to their tenant's
/// highest, as its page writes it.
fn cuts(policies: &PolicyRegistry) -> u64 {
    let row = "smg_policy_tenant_priority_cut_total ";
    counted(policies, row).expect("the family of the cuts")
}

/// A placement with `class` in the priority header. The gateway states
/// only the tenant's fingerprint, or zero for a request with no tenant.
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

/// With the scheduler on or off, the spec built from its settings caps a
/// `system` request at `interactive`. The engine counts that cut and lets
/// the header at the cap and the one below it through at their own bands.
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

/// The gateway's own engine cuts a request's band to its tenant's highest,
/// ahead of its admission. The spec holds every band up to zero behind the
/// worker's one send, and its `tenants` holds one tenant to the band zero.
/// That tenant's request of the band -100 keeps its band and takes the
/// send: nothing is cut. Its next request asks for `interactive`. The engine
/// cuts it to zero, so it takes a ticket and waits. Another tenant's
/// request of the band 100 is held by nothing, and is placed though the
/// load limit is full. The engine's page counts the one cut.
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

/// The key `"*"` of `tenants` bounds every tenant that the section does
/// not name, and a request of no tenant with them: here to the band zero.
/// The spec's default would allow 100. A request with no tenant that
/// asks for `interactive` is cut to zero behind the worker's one send.
/// It takes a ticket and waits, and the engine's page counts the cut.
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

/// A reload between a request's read and its admission. The request is
/// read under a spec that reads no tenant, so it states none. The spec
/// that admits it caps its tenant and `"*"` at zero: it counts against
/// `"*"`, never against no cap. Its `interactive` band is cut to zero
/// behind the worker's one send, and it takes a ticket.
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

/// [`ask_as`] for a pair over `pairs`.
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

/// A pair's band is cut to its tenant's highest as a single request's is.
/// The spec holds every band up to zero behind the one send of the pair's
/// prefill worker, and its `tenants` holds one tenant to the band zero.
/// That tenant's pair of the band -100 keeps its band and takes the send:
/// nothing is cut. Its next pair asks for `interactive`. The engine cuts it
/// to zero, so the pair takes a ticket and waits. Another tenant's pair of
/// the band 100 is held by nothing, and is placed though the load limit is
/// full. The engine's page counts the one cut.
#[tokio::test(start_paused = true)]
async fn a_tenants_highest_band_holds_its_pair_that_asks_for_a_higher_one() {
    let registry = Arc::new(one_pair());
    let spec = tenant_bound(&holding_spec(60_000, true), BOUND_TENANT, false);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

/// The tickets of the band -100 that the admission `batch` ended under
/// `end`, as the engine's page of series says it.
fn ended(policies: &PolicyRegistry, end: &str) -> u64 {
    let row = format!(
        r#"smg_policy_admission_tickets_total{{admission="batch",band="-100",end="{end}"}} "#
    );
    counted(policies, &row).unwrap_or(0)
}

/// A band's starved ticket is tried first past its threshold. The
/// admission holds every band up to zero behind the worker's one send, and
/// its queue of the band -100 alone gives it a threshold of ten
/// seconds. A request of that band and one of the band zero each take a
/// ticket. Room opens under the threshold, and the higher band's ticket
/// goes first: the band -100 still waits. A second request of the band
/// zero takes a ticket, and the case's clock passes the threshold while
/// the send is kept. Room then opens again, and the starved ticket takes
/// it ahead of the higher band's ticket, which still waits. The starved
/// request is placed with its ticket, and the engine's page counts that
/// ticket once under the end `aged`, and under no turn.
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
    // A second past the threshold: under a paused clock a ticket's age
    // reads a moment short of the time slept.
    tokio::time::sleep(Duration::from_secs(11)).await;
    drop(placed);
    let hold = low.await.expect("the starved ticket's turn comes");
    let waits = futures::poll!(&mut next).is_pending();
    assert!(waits, "the higher band's ticket still waits");
    let placed = ask(&registry, &policies, Some(&hold));
    assert!(placed.is_ok(), "the starved request is placed at its turn");
    assert_eq!(ended(&policies, "aged"), 1, "the ticket's end is aged");
    assert_eq!(ended(&policies, "turn"), 0, "and no turn");
}

/// The token ids that the cases of a band's order state: a request's size
/// is the count of them that it states.
static IDS: [u32; 8] = [0; 8];

/// [`banded_spec`] whose load limit reads a worker's tokens: ten tokens a
/// worker, in the place of one send. Its queue of the band -100 states a
/// threshold of ten seconds, and `order` as its order.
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

/// [`single_under`] the spec of [`ordered_spec`] with `order`.
fn ordered(order: &str) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&ordered_spec(order))
}

/// One ask of the gateway's engine for a request of the band -100 whose
/// prompt is `size` tokens, with `hold` lent.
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

/// A large request and a small one behind it in the queue of the band
/// -100. Two requests of six and of four tokens are placed, so that the
/// worker stands at its limit of ten. A request of eight tokens then
/// takes a ticket, and one of two tokens takes the next. The answer is
/// the two placements, and the two waits in the order of their tickets.
/// The end of the second placement leaves the worker at six tokens: it
/// has room again.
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
    tokio::time::sleep(Duration::from_secs(11)).await;
    drop(leaves);
    let hold = large.await.expect("the starved request's turn comes");
    let placed = ask_sized(&registry, &policies, 8, Some(&hold));
    assert!(placed.is_ok(), "the starved request is placed at its turn");
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "no request passes the starved one");
}

/// The policies of a gateway over `registry` under a controller's address,
/// bounded at two requests in flight: it keeps one held request. Its
/// engine is the case's own, under a spec that holds ([`holding_spec`]) on
/// a queue of two tickets: a controller's ticket waits at the same place
/// of a route.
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
    RequestHold::keep(Some(&hold), engine, ticket, None);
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

/// A request held again under another ticket takes that ticket's block,
/// here none: its refusal carries no header of the first ticket's block.
#[tokio::test(start_paused = true)]
async fn a_new_ticket_replaces_the_refusal_block_of_the_last() {
    let (registry, policies) = single_under(&with_scheduler_refusal(60_000, false));
    let engine = policies.engine().expect("an engine");
    // A ticket of another request, given up at its turn.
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
    RequestHold::keep(Some(&hold), engine, other, None);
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

/// What a route awaits for one more request that the engine holds.
fn held_once(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Turning {
    let hold = RequestHold::default();
    assert!(ask(registry, policies, Some(&hold)).is_err());
    assert!(hold.waits(), "the engine issues a ticket");
    turn(hold, policies).expect("the request is held")
}

/// One more request that the engine holds is one too many for the gateway:
/// its route answers a full hold's 429 at once, with the hint of one
/// second.
async fn one_too_many(registry: &WorkerRegistry, policies: &PolicyRegistry) {
    let std::task::Poll::Ready(Err(refusal)) = futures::poll!(held_once(registry, policies)) else {
        panic!("one held request too many is refused at once");
    };
    let limit = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(read(&refusal), (limit, HOLD_FULL_CODE, Some("1")));
}

/// Under a controller's address a gateway keeps fewer held requests than
/// its bound on requests in flight: one, at a bound of two. The first held
/// request waits. The next takes a ticket too and would be one too many:
/// its route answers a full hold's 429 at once, with the hint of one
/// second, and its hold's drop gives the ticket up, so the engine issues
/// the request behind it a ticket again. The first request keeps its place
/// behind its turn, while its route asks again: the next is still
/// refused. It lets the place go where it is placed, and a wait whose
/// client leaves lets its own go: the next held request waits.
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
    // The request's route asks again now: no wait stands, and the place does.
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

/// A request that already waits keeps its place where it is held again:
/// its later wait reads the room no more. The first request's turn comes
/// and its route asks again. A request that comes in between is one too
/// many, whatever becomes of it. The ask again is answered the ticket once
/// more, under its own number, as a controller answers that queues the
/// request again. The first request then waits again: no full hold
/// refuses it.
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
    RequestHold::keep(Some(&hold), engine, ticket, None);
    assert!(hold.waits(), "the request is held again");
    let mut again = turn(hold, &policies).expect("the request waits again");
    if let std::task::Poll::Ready(Err(refusal)) = futures::poll!(&mut again) {
        let code = read(&refusal).1;
        assert_ne!(code, HOLD_FULL_CODE, "a later wait reads the room again");
    }
    drop(between);
}

/// A pair that was held holds no place once it is placed. Its route reads
/// the hold behind the ask that placed it, and that read lets the place
/// go: ahead of the pair's send and of its answer, however long the route
/// keeps the pair. So the next held pair waits while the first one's
/// placement stands.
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

/// A pair that a full hold or a closed step refused is answered as a
/// single request is, for no side: the pair's judge reads the same typed
/// word, here of a shed handed to it as the engine makes one.
#[test]
fn a_pair_the_hold_refused_is_answered_for_no_side() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

/// [`holding_spec`] for a pair whose decode is asked again behind its
/// prefill (`decode: after-prefill`), with its one load limit on the decodes.
fn later_spec() -> PolicySpec {
    let mut document = holding_spec(60_000, true);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let batch = document.admissions.get_mut("batch");
    let limits = &mut batch.expect("the spec's admission").load_limits;
    let listed = limits.remove("prefill").expect("the prefill role");
    limits.insert("decode".to_owned(), listed);
    document
}

/// A decode call that takes no decode leaves the pair's part on the
/// decodes' load limit. The gateway's table takes the spec, and the one
/// decode's load limit takes one send. The first pair books its part there.
/// Its prefill is sent, and its route asks the decode again under a rule
/// that refuses every decode: the call takes none, and the first decision's
/// decode stands. The call's issue was counted as a send, and the call gave
/// that side up: the send has ended, and the load limit lets it go. The
/// pair's part stands on the load limit again, so the next pair finds no
/// room and takes a ticket. It waits on while the engine reads the load
/// limit again: the part holds its place, and no count of the call does.
/// The first pair is given up, and the next pair is placed at its turn.
#[tokio::test(start_paused = true)]
async fn a_decode_call_that_takes_no_decode_keeps_the_pairs_part_on_its_line() {
    let registry = Arc::new(one_pair());
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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
    // The engine's upkeep reads the load limit again, with the call's send
    // ended.
    tokio::time::sleep(Duration::from_secs(5)).await;
    let waits = futures::poll!(&mut wait).is_pending();
    assert!(waits, "the pair's part holds the load limit");
    drop((ahead, first));
    let hold = wait.await.expect("the turn comes");
    let placed = ask(Some(&hold));
    assert!(placed.is_ok(), "the next pair is placed at its turn");
}

/// The policies of a gateway over `registry` whose engine holds nothing
/// and counts what it would hold. Its admission `batch` writes no mode, so
/// it is under `count-only`, and it states a share: this host's part is half
/// of the room of its one load limit, which takes four sends a worker. The spec
/// is checked over the gateway's own table, as the gateway's start checks
/// one, and the engine's task runs on the case's runtime.
fn logging_at_a_share(registry: &Arc<WorkerRegistry>) -> PolicyRegistry {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{"share":0.5,
            "load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":10,"max":30},
                "queues":[{"priority":-1,"size":500,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(registry, &document));
    policies
}

/// What the admission `batch` counted of the band -100 under the engine of
/// `policies`, as the engine's page of series says it: the requests that
/// passed, and those it would hold.
fn logged(policies: &PolicyRegistry) -> [u64; 2] {
    ["passed", "would-hold"].map(|result| {
        let row = format!(
            r#"smg_policy_admission_requests_total{{admission="batch",band="-100",result="{result}"}} "#
        );
        counted(policies, &row).unwrap_or(0)
    })
}

#[tokio::test]
async fn a_log_only_admission_at_a_share_books_a_request_until_its_send() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = logging_at_a_share(&registry);
    let place = || ask(&registry, &policies, None).expect("no request waits under count-only");
    let unsent = [place(), place(), place(), place()];
    assert_eq!(
        logged(&policies),
        [2, 2],
        "two parts bring the worker to this host's half ahead of a send"
    );
    drop(unsent);
    let next = place();
    assert_eq!(
        logged(&policies),
        [3, 2],
        "a request given up books its part no more"
    );
    drop(next);
}

/// [`holding_spec`] for a single request, with a sessions rule beside the
/// admission, whose load limit takes two sends a worker. The rule pins a
/// key under the header `x-talk` to its worker, with no cap, and keeps a
/// request it places alone from the profile (`rule_placed: untold`).
fn keeping_spec() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk","inflight_cap":65535,
                              "rule_placed":"untold"}},
        "admissions":{"batch":{
            "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":0,"size":1,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch",
            "sessions":"sticky"}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

/// [`ask`] for a request that carries `headers`.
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

/// A key's two requests under [`keeping_spec`], each sent: the answer and
/// the send's guard of each. The key's first request is the profile's own,
/// and its send pins the key. Its next request is placed by that pin
/// alone: the profile is told nothing of it.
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
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let engine = engine_under(&registry, &keeping_spec());
    policies.set_engine(engine);
    // The engine's task takes the channel and reads the registry at its
    // first run, ahead of the case's first request. The feed publishes
    // nothing: no worker reports.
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

/// A placed request that an arrival puts out, under its handler's watch.
#[path = "hold/put_out.rs"]
mod put_out;

/// The load limits a spec of the routing flags writes.
#[path = "hold/flag_limits.rs"]
mod flag_limits;
