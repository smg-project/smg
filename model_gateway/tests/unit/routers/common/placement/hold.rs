//! A route's hold for an admission of the policy spec, over the gateway's
//! own engine. A request that an admission holds waits on its ticket and
//! is asked again at its turn. A wait that runs out and a full hold answer
//! 503, each under its own code, and the close answers the shutdown's 503.
//! Under a written `refusal` block the first two answer by the block's
//! status and with its headers, and so does a rate limit's refusal.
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
//! under it at their part of the load limit, while its own band is placed
//! into the reserve. Past the band's threshold its starved ticket takes
//! the next room ahead of a higher band's ticket.
//!
//! Three more are of a tenant's highest band, the spec's `tenants`. The
//! engine cuts a request's band to it ahead of the admission, so a request
//! that states a higher band is held as one of its tenant's highest is.
//! The key `"*"` bounds a request of no tenant too, and a pair's band is
//! cut as a single request's is.
//!
//! Three cases are of a band's queue order, under a load limit that sizes
//! a request by its tokens. Room opens for a small request alone, behind a
//! large one of its band. Under `fifo` it waits, and under `first-fit` it
//! is placed while the large one waits. Past the queue's threshold no
//! request passes the large one. The orders that choose among the tickets
//! that fit have their cases in a file of their own ([`queue_orders`]).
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
    routers::common::retry::is_retryable_response,
};

mod queue_orders;

/// The pool of the single cases' one worker.
const POOL: RoutingPool = RoutingPool::GrpcPipelineRegular;

/// A spec that holds. The admission `batch` holds every band up to zero
/// behind one load limit of one send a worker: a pair's load limit reads
/// its prefill pool. So it holds a request that states no band too, as a
/// route's case sends one. It keeps one ticket, waits `wait_ms` at the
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
            r#""pool":"prefill","#,
            r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#,
        )
    } else {
        ("", r#""profile":"p""#)
    };
    let (view, used) = if by_report {
        (
            r#""view":{"max_report_age_ms":15000},"#,
            r#""load.queued":1,"sent.requests":1"#,
        )
    } else {
        ("", r#""sent.requests":1"#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{view}
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":[{{{pool}"used":{{{used}}},"capacity_per_worker":1}}],
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":{{"max":0}},"size":1,"timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// `document` with its first binding under the admission `batch`, whose
/// limits are `limits` as a spec writes them.
pub(crate) fn limited_spec(mut document: PolicySpec, limits: serde_json::Value) -> PolicySpec {
    let limits = serde_json::json!({ "rate_limits": limits });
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

/// A request that finds no room takes a ticket, and its route's hold keeps
/// it. The route waits, and no ask stands in its frame meanwhile. Room
/// opens where the request ahead is given up, and the turn comes at the
/// engine's upkeep. The next ask states the ticket with the wait left to
/// it, and the engine places the request. That ask leaves nothing in its
/// hold.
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
/// route answers 503 under the wait's own code, with the admission's retry
/// hint.
#[tokio::test(start_paused = true)]
async fn a_wait_that_runs_out_answers_503_under_its_own_code() {
    let (registry, policies) = single(50);
    let (_first, wait) = held_behind(&registry, &policies);
    let refusal = wait.await.err().expect("no turn came");
    let own = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (own, HOLD_TIMEOUT_CODE, Some("3")));
}

/// The admission keeps one ticket. A request that would take a second is
/// refused by the engine's typed word: every route answers 503 under the
/// hold's own code, with the hint, and the request's hold keeps nothing.
#[tokio::test(start_paused = true)]
async fn a_full_hold_answers_503_under_its_own_code() {
    let (registry, policies) = single(60_000);
    let (_first, _wait) = held_behind(&registry, &policies);
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the hold is full");
    assert!(!hold.waits(), "a refusal is no ticket");
    let refusal = judged(&registry, miss);
    let own = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (own, HOLD_FULL_CODE, Some("3")));
}

/// A spec that holds ([`holding_spec`]) whose scheduler writes a `refusal`
/// block: the status 529, and the header `x-busy`.
fn refusing_spec(wait_ms: u32, pair: bool) -> PolicySpec {
    let mut document = holding_spec(wait_ms, pair);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    let written = serde_json::json!({ "status": 529, "headers": { "x-busy": "queue" } });
    scheduler.refusal = serde_json::from_value(written).expect("a block");
    document
}

/// The policies of a gateway over `registry` whose engine runs `document`.
fn under(registry: &Arc<WorkerRegistry>, document: &PolicySpec) -> PolicyRegistry {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(registry, document));
    policies
}

/// What a refusal bears of a `refusal` block that writes the header
/// `x-busy`: its status, its own code and hint ([`read`]), and the
/// header's text.
fn read_block(refusal: &Response) -> (u16, &str, Option<&str>, Option<&str>) {
    let (status, code, hint) = read(refusal);
    let busy = refusal.headers().get("x-busy");
    let busy = busy.map(|text| text.to_str().expect("a printable text"));
    (status.as_u16(), code, hint, busy)
}

/// The scheduler's `refusal` block answers a full hold and a wait that
/// runs out: each bears the block's status and its header, under its own
/// code, with the admission's retry hint. The wait is answered by the
/// block that the ask which held the request read, kept beside its
/// ticket.
#[tokio::test(start_paused = true)]
async fn a_schedulers_refusal_block_answers_a_full_hold_and_a_wait_that_runs_out() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = under(&registry, &refusing_spec(50, false));
    let (_first, wait) = held_behind(&registry, &policies);
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the hold is full");
    let full = judged(&registry, miss);
    let written = (529, HOLD_FULL_CODE, Some("3"), Some("queue"));
    assert_eq!(read_block(&full), written);
    let late = wait.await.err().expect("no turn came");
    let written = (529, HOLD_TIMEOUT_CODE, Some("3"), Some("queue"));
    assert_eq!(read_block(&late), written);
}

/// A pair's full hold is answered by the scheduler's block too: the
/// pair's judge is handed the block that the pair's request read.
#[tokio::test(start_paused = true)]
async fn a_schedulers_refusal_block_answers_a_pairs_full_hold() {
    let registry = Arc::new(one_pair());
    let policies = under(&registry, &refusing_spec(60_000, true));
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| ask_pair(&registry, &policies, &pairs, hold);
    let _first = ask(None).expect("the load limit has room");
    let held = RequestHold::default();
    assert!(ask(Some(&held)).is_err(), "the load limit is full");
    assert!(held.waits(), "the pair takes the hold's one ticket");
    let next = RequestHold::default();
    let PairFailure { role, verdict } = *ask(Some(&next)).err().expect("the hold is full");
    assert_eq!(role, WorkerRole::Single);
    let PlacementFailure::Refused(full) = verdict else {
        panic!("{verdict:?}");
    };
    let written = (529, HOLD_FULL_CODE, Some("3"), Some("queue"));
    assert_eq!(read_block(&full), written);
}

/// A rate limit's `refusal` block answers the limit's refusal: the answer
/// bears the block's status and its header, under the limit's own code,
/// with the limit's retry hint, and its message names the amount that had
/// no room.
#[tokio::test]
async fn a_limits_refusal_block_answers_its_refusal() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let written = serde_json::json!({ "status": 529, "headers": { "x-busy": "limit" } });
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce", "refusal": written },
    ]);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let policies = under(&registry, &limited_spec(document, limits));
    let ask = || {
        let inputs = PlacementInputs::default();
        select_single(
            &registry,
            &policies,
            MODEL,
            POOL,
            None,
            inputs,
            Stated::nothing,
        )
    };
    drop(ask().expect("the minute's one request"));
    let refusal = judged(&registry, ask().expect_err("the limit refuses the next"));
    let (status, code, hint, busy) = read_block(&refusal);
    assert_eq!(
        (status, code, busy),
        (529, POLICY_RATE_LIMIT_CODE, Some("limit"))
    );
    assert!(hint.is_some(), "the limit's hint");
    assert_eq!(amount_with_no_room(refusal).await, "requests");
}

/// The close of the step, a shutdown's first act, ends a wait: the route
/// answers the shutdown's 503 with the hint. A request that would take a
/// ticket behind the close is refused by the engine's typed word, and
/// answered the same.
#[tokio::test(start_paused = true)]
async fn the_close_answers_the_shutdowns_503_to_a_wait_and_behind_it() {
    let (registry, policies) = single(60_000);
    let (_first, wait) = held_behind(&registry, &policies);
    policies.engine().expect("an engine").close_admission();
    let down = StatusCode::SERVICE_UNAVAILABLE;
    let refusal = wait.await.err().expect("the step is closed");
    assert_eq!(read(&refusal), (down, SERVER_SHUTTING_DOWN_CODE, Some("3")));
    let hold = RequestHold::default();
    let miss = ask(&registry, &policies, Some(&hold)).expect_err("the step is closed");
    assert!(!hold.waits(), "a refusal is no ticket");
    let refusal = judged(&registry, miss);
    assert_eq!(read(&refusal), (down, SERVER_SHUTTING_DOWN_CODE, Some("3")));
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
    own["priority"] = serde_json::json!({ "min": -100, "max": -100 });
    let under = serde_json::json!({ "priority": { "max": -101 }, "size": 2, "timeout_ms": 60_000 });
    let over = serde_json::json!({
        "priority": { "min": -99, "max": 0 },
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
/// ticket. The first one's route answers 503 under the wait's own code,
/// with the admission's hint, at that queue's time. The other still waits,
/// and it is placed once room opens.
#[tokio::test(start_paused = true)]
async fn a_bands_own_wait_refuses_its_ticket_while_another_bands_waits_on() {
    let words = serde_json::json!({ "timeout_ms": BAND_WAIT_MS });
    let (registry, policies) = banded(words);
    let (first, own) = held_behind(&registry, &policies);
    let other = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &other).is_err());
    let mut other = turn(other, &policies).expect("the band zero waits");
    let began = tokio::time::Instant::now();
    let refusal = own.await.err().expect("no turn came");
    let own = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (own, HOLD_TIMEOUT_CODE, Some("3")));
    let waited = began.elapsed();
    let band = Duration::from_millis(BAND_WAIT_MS.into());
    let at_its_time = (band..Duration::from_secs(1)).contains(&waited);
    assert!(at_its_time, "the band's own wait: {waited:?}");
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
/// answers 503 under the hold's own code, with the admission's hint, and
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
    let own = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (own, HOLD_FULL_CODE, Some("3")));
    let other = RequestHold::default();
    assert!(ask_in_band_zero(&registry, &policies, &other).is_err());
    assert!(other.waits(), "a band of another queue takes a ticket");
}

/// A gateway's two regular workers, and its policies under [`banded_spec`]
/// whose queue reserves half of every load limit. The spec's one load
/// limit takes one send a worker, so its ceiling is two sends. The bands
/// under the queue's band -100 read one of them, and that band reads both.
fn reserving() -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let workers = [
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ];
    let registry = Arc::new(pd_registry(&workers));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let words = serde_json::json!({ "reserved_share": 0.5 });
    policies.set_engine(engine_under(&registry, &banded_spec(words)));
    (registry, policies)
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

/// A queue's reserve keeps its share of a load limit from the bands under
/// the queue, in a gateway alone. The admission's queue of one band
/// names the band -100 and reserves half of the load limit, which takes
/// two sends. A request of the band -200 takes one. The next of that band
/// finds its band's part full and takes a ticket, with one send free. A
/// request of the queue's band is placed meanwhile: it takes the reserve's
/// send. With the first placement given up that send still fills the lower
/// band's part, and the ticket waits on. Once it is given up too the held
/// request's turn comes, and it is placed.
#[tokio::test(start_paused = true)]
async fn a_bands_reserve_holds_the_bands_under_it_while_its_own_band_is_placed() {
    let (registry, policies) = reserving();
    let ask_low = |hold: Option<&RequestHold>| ask_under_the_queue(&registry, &policies, hold);
    let first = ask_low(None).expect("under its band's part");
    let hold = RequestHold::default();
    let held = ask_low(Some(&hold)).is_err();
    assert!(held, "its band's part is one send");
    assert!(hold.waits(), "the request takes a ticket");
    let mut wait = turn(hold, &policies).expect("the request waits");
    let own = ask(&registry, &policies, None).expect("the reserve's send");
    drop(first);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waits = futures::poll!(&mut wait).is_pending();
    assert!(waits, "one send in flight fills the lower band's part");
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
    let mut tenants = serde_json::Map::new();
    tenants.insert(tenant.to_owned(), highest.clone());
    if others {
        tenants.insert("*".to_owned(), highest);
    }
    text["tenants"] = tenants.into();
    serde_json::from_value(text).expect("a spec with the section `tenants`")
}

/// The engine's count of the requests whose band it cut to their tenant's
/// highest, as its page writes it.
fn cuts(policies: &PolicyRegistry) -> u64 {
    let row = "smg_policy_tenant_priority_cut_total ";
    counted(policies, row).expect("the family of the cuts")
}

/// The gateway's own engine cuts a request's band to its tenant's highest,
/// ahead of its admission. The spec holds every band up to zero behind the
/// worker's one send, and its `tenants` holds one tenant to the band zero.
/// That tenant's request of the band -100 keeps its band and takes the
/// send: nothing is cut. Its next request states the band 100. The engine
/// cuts it to zero, so it takes a ticket and waits. Another tenant's
/// request of the band 100 is held by nothing, and is placed though the
/// load limit is full. The engine's page counts the one cut.
#[tokio::test(start_paused = true)]
async fn a_tenants_highest_band_holds_its_request_that_states_a_higher_one() {
    let spec = tenant_bound_spec(60_000, BOUND_TENANT, false);
    let (registry, policies) = single_under(&spec);
    let hold = RequestHold::default();
    let first = ask_as(&registry, &policies, (BOUND_TENANT, -100), &hold);
    let _first = first.expect("the load limit has room");
    assert_eq!(cuts(&policies), 0, "a lower band is its request's own");

    let hold = RequestHold::default();
    let cut = ask_as(&registry, &policies, (BOUND_TENANT, 100), &hold);
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the request takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");

    let other = RequestHold::default();
    let free = ask_as(&registry, &policies, ("auth:other", 100), &other);
    assert!(free.is_ok(), "another tenant's band is its own");
    assert!(!other.waits(), "no ticket is taken for it");
    assert_eq!(cuts(&policies), 1, "nothing of it is cut");
}

/// The key `"*"` of `tenants` bounds every tenant that the section does
/// not name, and a request of no tenant with them: here to the band zero.
/// A request that states no tenant and the band 100 is cut to zero behind
/// the worker's one send. It takes a ticket and waits, and the engine's
/// page counts the cut.
#[tokio::test(start_paused = true)]
async fn the_key_of_every_other_tenant_bounds_a_request_of_no_tenant() {
    let spec = tenant_bound_spec(60_000, BOUND_TENANT, true);
    let (registry, policies) = single_under(&spec);
    let _first = ask(&registry, &policies, None).expect("the load limit has room");
    let hold = RequestHold::default();
    let cut = ask_as(&registry, &policies, ("", 100), &hold);
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the request takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");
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
/// nothing is cut. Its next pair states the band 100. The engine cuts it
/// to zero, so the pair takes a ticket and waits. Another tenant's pair of
/// the band 100 is held by nothing, and is placed though the load limit is
/// full. The engine's page counts the one cut.
#[tokio::test(start_paused = true)]
async fn a_tenants_highest_band_holds_its_pair_that_states_a_higher_one() {
    let registry = Arc::new(one_pair());
    let spec = tenant_bound(&holding_spec(60_000, true), BOUND_TENANT, false);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(&registry, &spec));
    let pairs = pairs_of(&registry, &policies);
    let ask = |stated: (&str, i32), hold: &RequestHold| {
        ask_pair_as(&registry, &policies, &pairs, stated, hold)
    };
    let hold = RequestHold::default();
    let first = ask((BOUND_TENANT, -100), &hold);
    let _first = first.expect("the load limit has room");
    assert_eq!(cuts(&policies), 0, "a lower band is its pair's own");

    let hold = RequestHold::default();
    let cut = ask((BOUND_TENANT, 100), &hold);
    assert!(cut.is_err(), "the cut band is one that the admission holds");
    assert!(hold.waits(), "the pair takes a ticket");
    assert_eq!(cuts(&policies), 1, "the cut is counted");

    let other = RequestHold::default();
    let free = ask(("auth:other", 100), &other);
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

/// [`banded_spec`] whose load limit sizes a request by its tokens: ten
/// tokens a worker, in the place of one send. Its queue of the band -100
/// states a threshold of ten seconds, and `order` as its order.
fn ordered_spec(order: &str) -> PolicySpec {
    let words = serde_json::json!({
        "starvation_threshold_ms": 10_000,
        "order": order,
    });
    let mut text = serde_json::to_value(banded_spec(words)).expect("the spec's text");
    let sized = serde_json::json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 10 }]);
    text["admissions"]["batch"]["load_limits"] = sized;
    serde_json::from_value(text).expect("a spec whose load limit reads tokens")
}

/// [`single_under`] the spec of [`ordered_spec`] with `order`.
fn ordered(order: &str) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&ordered_spec(order))
}

/// The time a case of a band's order sleeps behind room that opens: a
/// second and a half. The engine's upkeep comes once a second, so one whole
/// pass of it reads the room ahead of the case's next row.
const PAST_A_PASS: Duration = Duration::from_millis(1_500);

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
/// -100. Two requests of five and of four tokens are placed, so that one
/// token of the load limit's ten stays free. A request of eight tokens
/// then takes a ticket, and one of two tokens takes the next. The answer
/// is the two placements, and the two waits in the order of their tickets.
/// The end of the second placement leaves five tokens free: room for the
/// small request, and none for the large one.
fn small_behind_large(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) -> ([Placed; 2], [Turning; 2]) {
    let stays = ask_sized(registry, policies, 5, None).expect("room for five tokens");
    let leaves = ask_sized(registry, policies, 4, None).expect("room for four more");
    let large = RequestHold::default();
    assert!(ask_sized(registry, policies, 8, Some(&large)).is_err());
    let large = turn(large, policies).expect("the large request waits");
    let small = RequestHold::default();
    assert!(ask_sized(registry, policies, 2, Some(&small)).is_err());
    let small = turn(small, policies).expect("the small request waits");
    ([stays, leaves], [large, small])
}

/// Under `fifo` a small request waits behind a large one of its band. Room
/// opens for the small request alone, and neither goes: the band's first
/// ticket does not fit, and no ticket passes it.
#[tokio::test(start_paused = true)]
async fn under_fifo_a_small_request_waits_behind_a_large_one_that_does_not_fit() {
    let (registry, policies) = ordered("fifo");
    let ([_stays, leaves], [mut large, mut small]) = small_behind_large(&registry, &policies);
    drop(leaves);
    tokio::time::sleep(PAST_A_PASS).await;
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "the small request waits behind the large one");
    let waits = futures::poll!(&mut large).is_pending();
    assert!(waits, "the large request does not fit");
}

/// Under `first-fit` the small request is placed while the large one
/// waits. Room opens for the small request alone, under the queue's
/// threshold: its turn comes past the band's first ticket, and it is
/// placed with its ticket. The large request still waits.
#[tokio::test(start_paused = true)]
async fn under_first_fit_a_small_request_is_placed_while_a_large_one_waits() {
    let (registry, policies) = ordered("first-fit");
    let ([_stays, leaves], [mut large, small]) = small_behind_large(&registry, &policies);
    drop(leaves);
    let hold = small.await.expect("the small request's turn comes");
    let waits = futures::poll!(&mut large).is_pending();
    assert!(waits, "the large request still waits");
    let placed = ask_sized(&registry, &policies, 2, Some(&hold));
    assert!(placed.is_ok(), "the small request is placed at its turn");
}

/// Past the queue's threshold no request passes the large one. The two
/// requests wait eleven seconds, a second past the threshold: under a
/// paused clock a ticket's age reads a moment short of the time slept.
/// Room then opens for the small request alone, and neither goes: the
/// large request is starved, and under `first-fit` no ticket passes a
/// starved one.
#[tokio::test(start_paused = true)]
async fn past_its_threshold_no_request_passes_a_large_one_under_first_fit() {
    let (registry, policies) = ordered("first-fit");
    let ([_stays, leaves], [mut large, mut small]) = small_behind_large(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(11)).await;
    drop(leaves);
    tokio::time::sleep(PAST_A_PASS).await;
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "no request passes the starved one");
    let waits = futures::poll!(&mut large).is_pending();
    assert!(waits, "the large request does not fit");
}

/// The policies of a gateway over `registry` under a controller's address,
/// bounded at two requests in flight: it keeps one held request. Its
/// engine is the case's own, under a spec that holds ([`holding_spec`]) on
/// a queue of two tickets: a controller's ticket waits at the same place
/// of a route.
fn bounded_at_two(registry: &Arc<WorkerRegistry>, pair: bool) -> PolicyRegistry {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        max_concurrent_requests: 2,
        ..RouterConfig::default()
    };
    let policies = PolicyRegistry::of_config(&config);
    let mut text = serde_json::to_value(holding_spec(60_000, pair)).expect("the spec's text");
    text["admissions"]["batch"]["scheduler"]["queues"][0]["size"] = 2.into();
    let document: PolicySpec = serde_json::from_value(text).expect("a spec of two tickets");
    policies.set_engine(engine_under(registry, &document));
    policies
}

/// What a route awaits for one more request that the engine holds.
fn held_once(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Turning {
    let hold = RequestHold::default();
    assert!(ask(registry, policies, Some(&hold)).is_err());
    assert!(hold.waits(), "the engine issues a ticket");
    turn(hold, policies).expect("the request is held")
}

/// One more request that the engine holds is one too many for the gateway:
/// its route answers a full hold's 503 at once, with the hint of one
/// second.
async fn one_too_many(registry: &WorkerRegistry, policies: &PolicyRegistry) {
    let std::task::Poll::Ready(Err(refusal)) = futures::poll!(held_once(registry, policies)) else {
        panic!("one held request too many is refused at once");
    };
    let own = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (own, HOLD_FULL_CODE, Some("1")));
}

/// Under a controller's address a gateway keeps fewer held requests than
/// its bound on requests in flight: one, at a bound of two. The first held
/// request waits. The next takes a ticket too and would be one too many:
/// its route answers a full hold's 503 at once, with the hint of one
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
    RequestHold::keep(Some(&hold), engine, &Unplaced::Held(ticket), None);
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
    let full = StatusCode::SERVICE_UNAVAILABLE;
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
            &registry, &policies, MODEL, &pairs, None, &inputs, &refused, None, None, None, None,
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
    batch.expect("the spec's admission").load_limits[0].pool = Some("decode".to_owned());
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
            "load_limits":[{"used":{"sent.requests":1},"capacity_per_worker":4}],
            "scheduler":{"retry_after_s":{"min":10,"max":30},
                "queues":[{"priority":{"max":-1},"size":500,"timeout_ms":60000}]}}},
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

/// The gateway's start takes an admission under `count-only` that states a
/// share under 1, and the engine books a request that passes until its
/// send. The one worker's load limit has room for four sends, and this host's
/// half is two. Three requests of a held band pass, the half and one request
/// more, and nothing of them is sent yet: the fourth finds their parts in the
/// load limit and is counted `would-hold`. It is placed all the same, since
/// no request waits under `count-only`. A request given up ahead of its send
/// books its part no more: with the four given up, the next passes.
#[tokio::test]
async fn a_log_only_admission_at_a_share_books_a_request_until_its_send() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = logging_at_a_share(&registry);
    let place = || ask(&registry, &policies, None).expect("no request waits under count-only");
    let unsent = [place(), place(), place(), place()];
    assert_eq!(
        logged(&policies),
        [3, 1],
        "three parts stand in the load limit ahead of a send"
    );
    drop(unsent);
    let next = place();
    assert_eq!(
        logged(&policies),
        [4, 1],
        "a request given up books its part no more"
    );
    drop(next);
}

/// [`holding_spec`] for a single request, with a sessions rule beside the
/// admission. The rule pins a key under the header `x-talk` to its worker,
/// with no cap, and keeps a request it places alone from the profile
/// (`rule_placed: untold`).
fn keeping_spec() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk","inflight_cap":65535,
                              "rule_placed":"untold"}},
        "admissions":{"batch":{
            "load_limits":[{"used":{"sent.requests":1},"capacity_per_worker":1}],
            "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":{"max":0},"size":1,"timeout_ms":60000}]}}},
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

/// An admission's load limit stands beside a sessions rule that keeps its picks
/// from the profile, and counts the send of a request the rule kept. The
/// gateway's table takes the two together. The load limit takes one send a
/// worker, and the gateway has two workers: two sends fill it. A key's
/// first request is the profile's own: its send takes one place on the
/// load limit and pins the key. The key's next request is placed by that pin
/// alone, on the key's worker, where the profile's turn would take the
/// other: the profile is told nothing of it. Its send is said. No
/// profile's count takes it, the admissions' own count does, and the load limit
/// is full: a request with no key finds no room and takes a ticket. No
/// request is asked between the two sends: a load limit that a request finds
/// full stays closed until the engine's next pass, whatever is counted on
/// it then.
#[tokio::test]
async fn a_request_a_sessions_rule_kept_from_the_profile_fills_its_admissions_line() {
    let registry = Arc::new(pd_registry(&[
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ]));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(&registry, &keeping_spec()));
    let mut keyed = HeaderMap::new();
    keyed.insert("x-talk", "a".parse().expect("a header value"));
    let ask = |headers: Option<&HeaderMap>, hold: Option<&RequestHold>| {
        ask_with(&registry, &policies, headers, hold)
    };

    let first = ask(Some(&keyed), None).expect("the load limit has room for two");
    let _first = first.guard(None);
    let kept = ask(Some(&keyed), None).expect("the key's pin places its next request");
    assert_eq!(kept.url(), first.url(), "the pin's worker, not the turn's");
    let _kept = kept.guard(None);

    let hold = RequestHold::default();
    assert!(ask(None, Some(&hold)).is_err());
    assert!(hold.waits(), "the kept request's send is counted");
}

/// The end of a request that a sessions rule kept from the profile is told
/// to the admissions' own count, which took its send: the send leaves the
/// load limit at that end, as any send does. The load limit is filled as in
/// the case above, by the key's first request and by the one the rule kept,
/// and a request with no key waits. The kept request then ends, and the
/// turn comes at the engine's upkeep, inside five seconds of the case's own
/// clock. No worker reports in the case, and the key's first request stays
/// in flight: the room is of the kept request's end alone. A turn books its
/// request's part in the same step: the load limit reads the first
/// request's send and that part, two of two.
#[tokio::test(start_paused = true)]
async fn a_request_a_sessions_rule_kept_from_the_profile_leaves_its_line_at_its_end() {
    use smg_worker::load::state::TestFeed;

    let registry = Arc::new(pd_registry(&[
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ]));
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
    let mut keyed = HeaderMap::new();
    keyed.insert("x-talk", "a".parse().expect("a header value"));
    let ask = |headers: Option<&HeaderMap>, hold: Option<&RequestHold>| {
        ask_with(&registry, &policies, headers, hold)
    };

    let first = ask(Some(&keyed), None).expect("the load limit has room for two");
    let _first = first.guard(None);
    let kept = ask(Some(&keyed), None).expect("the key's pin places its next request");
    assert_eq!(kept.url(), first.url(), "the pin's worker, not the turn's");
    let kept_sent = kept.guard(None);
    let hold = RequestHold::default();
    assert!(ask(None, Some(&hold)).is_err());
    let wait = turn(hold, &policies).expect("the load limit is full: the request waits");

    drop(kept_sent);
    let turned = tokio::time::timeout(Duration::from_secs(5), wait).await;
    let hold = turned.expect("the kept request's end opens room");
    let hold = hold.expect("the turn comes");
    assert_eq!(
        lines(),
        [(2.0, 2.0)],
        "the first request's send and the part the turn books"
    );
    assert!(
        ask(None, Some(&hold)).is_ok(),
        "the request is placed at its turn"
    );
}

/// A placed request that an arrival puts out, under its handler's watch.
#[path = "hold/put_out.rs"]
mod put_out;
