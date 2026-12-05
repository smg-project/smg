//! A route's hold for an admission of the policy spec, over the gateway's
//! own engine. A request that an admission holds waits on its ticket and
//! is asked again at its turn. A wait that runs out and a full hold answer
//! 429, each under its own code, and the close answers the shutdown's 503.
//! Every ticket here is the engine's own: its spec holds the bands up to
//! zero behind one line of one send a worker.
//!
//! One case is of an admission under `log-only` at a share. The gateway's
//! table takes its spec, no request waits, and a request that passes is
//! booked until its send.
//!
//! The last case stands a line beside a sessions rule that keeps its picks
//! from the profile: the line counts the send of a request the rule kept.
//!
//! Two helpers serve the cases of other modules too: [`limited_spec`] puts
//! an admission's limits into a spec, and [`until`] waits for a step of
//! another task.

use axum::http::StatusCode;
use smg_grand_central::{
    document::{BindingAdmission, PolicySpec},
    engine::{Members, WorkerData, ADMISSION, ADMISSION_CLOSED},
};

use super::{
    tests::{one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    middleware::shutdown_notice::SERVER_SHUTTING_DOWN_CODE,
    routers::common::retry::is_retryable_response,
};

/// The pool of the single cases' one worker.
const POOL: RoutingPool = RoutingPool::GrpcPipelineRegular;

/// A spec that holds. The admission `batch` holds every band up to zero
/// behind one line of one send a worker: a pair's line reads its prefill
/// pool. So it holds a request that states no band too, as a route's case
/// sends one. It keeps one ticket, waits `wait_ms` at the longest and
/// hints three seconds. A case under a controller's address runs this spec
/// too.
pub(crate) fn holding_spec(wait_ms: u32, pair: bool) -> PolicySpec {
    holding_spec_by(false, wait_ms, pair)
}

/// [`holding_spec`], whose line reads a worker's queue beside its sends
/// where `by_report` says so, under an age limit of its reports. Where no
/// report comes such a line stands crossed: a request it holds gets no
/// turn.
pub(crate) fn holding_spec_by(by_report: bool, wait_ms: u32, pair: bool) -> PolicySpec {
    let (pool, plan) = if pair {
        (
            r#""pool":"prefill","#,
            r#""plan":"pd-pair","profiles":{"prefill":"p","decode":"p"}"#,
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
            "admissions":{{"batch":{{"enabled":true,"mode":"enforce","priority":{{"max":0}},
                "lines":[{{{pool}"used":{{{used}}},"capacity":1}}],
                "queue_timeout_ms":{wait_ms},"queue_size":1,
                "retry_after_s":{{"min":3,"max":3}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// `document` with its first binding under the admission `batch`, whose
/// limits are `limits` as a spec writes them.
pub(crate) fn limited_spec(mut document: PolicySpec, limits: serde_json::Value) -> PolicySpec {
    let limits = serde_json::json!({ "enabled": true, "limits": limits });
    let limits = serde_json::from_value(limits).expect("an admission");
    document.admissions.insert("batch".to_owned(), limits);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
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
fn engine_under(registry: &Arc<WorkerRegistry>, document: &PolicySpec) -> &'static InProcess {
    let config = RouterConfig::default();
    let spec = config.hosted_policy(document, &config.stage_table(None));
    let spec = spec.expect("the gateway's table takes the case's spec");
    let members = Arc::clone(registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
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

/// The wait of a request the engine holds behind the worker's one send:
/// the placement that took the send, and the wait the route awaits.
fn held_behind(registry: &WorkerRegistry, policies: &PolicyRegistry) -> (Placed, Turning) {
    let first = ask(registry, policies, None).expect("the line has room");
    let hold = RequestHold::default();
    assert!(ask(registry, policies, Some(&hold)).is_err());
    assert!(hold.waits(), "the line is full: the request takes a ticket");
    (first, turn(hold).expect("the request waits"))
}

/// The status, the code and the retry hint of a refusal of the spec, which
/// ends the gateway's own retries.
fn read(refusal: &Response) -> (StatusCode, &str, Option<&str>) {
    let ends = !is_retryable_response(refusal);
    assert!(ends, "the answer ends the retries");
    let hint = refusal.headers().get(RETRY_AFTER);
    let hint = hint.map(|sent| sent.to_str().expect("a number"));
    let code = error::extract_error_code_from_response(refusal);
    (refusal.status(), code, hint)
}

/// The answer the single judge gives a miss over the cases' worker.
fn judged(registry: &WorkerRegistry, miss: SingleMiss) -> Response {
    match single_failure(registry, MODEL, POOL, None, miss) {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    }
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
    assert!(turn(hold).is_none(), "a placed request waits no more");
}

/// A pair that an admission holds waits as a single request does. Its ask
/// leaves the ticket in the route's hold and is judged by nobody, and the
/// pair is placed at its turn, with the ticket.
#[tokio::test(start_paused = true)]
async fn a_held_pair_waits_for_its_turn_and_is_placed_with_its_ticket() {
    let registry = Arc::new(one_pair());
    let policies = holding(&registry, 60_000, true);
    let pairs = pairs_of(&registry, &policies);
    let ask = |hold: Option<&RequestHold>| {
        let inputs = PlacementInputs {
            hold,
            ..PlacementInputs::default()
        };
        select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, bulk, None,
        )
    };
    let first = ask(None).expect("the line has room");
    let hold = RequestHold::default();
    let failure = ask(Some(&hold)).err().expect("the line is full");
    assert!(hold.waits(), "the pair takes a ticket");
    let unjudged = matches!(failure.verdict, PlacementFailure::Unavailable);
    assert!(unjudged, "{failure:?}");
    assert_eq!(failure.role, WorkerRole::Single);
    let wait = turn(hold).expect("the pair waits");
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
    let refusal = wait.await.expect_err("no turn came");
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
    let refusal = wait.await.expect_err("the step is closed");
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
    let _first = ask(&registry, &policies, None).expect("the line has room");
    for _ in 0..2 {
        assert!(ask(&registry, &policies, None).is_err());
    }
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, Some(&hold)).is_err());
    assert!(hold.waits(), "no ticket stood on file ahead of this one");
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
            &registry, &policies, MODEL, &pairs, None, &inputs, &refused, None, None,
        );
        assert_eq!(role, WorkerRole::Single);
        let PlacementFailure::Refused(answer) = verdict else {
            panic!("{verdict:?}");
        };
        assert_eq!(read(&answer), (status, code, Some("5")));
    }
}

/// The policies of a gateway over `registry` whose engine holds nothing
/// and counts what it would hold. Its admission `batch` writes no mode, so
/// it is under `log-only`, and it states a share: this host's part is half
/// of the room of its one line, which takes four sends a worker. The spec
/// is checked over the gateway's own table, as the gateway's start checks
/// one, and the engine's task runs on the case's runtime.
fn logging_at_a_share(registry: &Arc<WorkerRegistry>) -> PolicyRegistry {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{"enabled":true,"share":0.5,
            "lines":[{"used":{"sent.requests":1},"capacity":4}],
            "queue_timeout_ms":60000,"queue_size":500,
            "retry_after_s":{"min":10,"max":30}}},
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
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    ["passed", "would-hold"].map(|result| {
        let row = format!(
            r#"smg_policy_admission_requests_total{{admission="batch",band="-100",result="{result}"}} "#
        );
        let count = page.lines().find_map(|line| line.strip_prefix(&row));
        count.map_or(0, |count| count.parse().expect("a count"))
    })
}

/// The gateway's start takes an admission under `log-only` that states a
/// share under 1, and the engine books a request that passes until its
/// send. The one worker's line has room for four sends, and this host's
/// half is two. Two requests of a held band pass, and nothing of them is
/// sent yet: the third finds their parts in the line and is counted
/// `would-hold`. It is placed all the same, since no request waits under
/// `log-only`. A request given up ahead of its send books its part no
/// more: with the three given up, the next passes.
#[tokio::test]
async fn a_log_only_admission_at_a_share_books_a_request_until_its_send() {
    let registry = Arc::new(pd_registry(&[("http://w:1", WorkerType::Regular, None)]));
    let policies = logging_at_a_share(&registry);
    let place = || ask(&registry, &policies, None).expect("no request waits under log-only");
    let unsent = [place(), place(), place()];
    assert_eq!(
        logged(&policies),
        [2, 1],
        "two parts stand in the line ahead of a send"
    );
    drop(unsent);
    let next = place();
    assert_eq!(
        logged(&policies),
        [3, 1],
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
        "admissions":{"batch":{"enabled":true,"mode":"enforce","priority":{"max":0},
            "lines":[{"used":{"sent.requests":1},"capacity":1}],
            "queue_timeout_ms":60000,"queue_size":1,
            "retry_after_s":{"min":3,"max":3}}},
        "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch",
            "sessions":{"sticky_header":"x-talk","inflight_cap":65535,
                        "rule_placed":"untold"}}]}"#;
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

/// An admission's line stands beside a sessions rule that keeps its picks
/// from the profile, and counts the send of a request the rule kept. The
/// gateway's table takes the two together. The line takes one send a
/// worker, and the gateway has two workers: two sends fill it. A key's
/// first request is the profile's own: its send takes one place on the
/// line and pins the key. The key's next request is placed by that pin
/// alone, on the key's worker, where the profile's turn would take the
/// other: the profile is told nothing of it. Its send is said. No
/// profile's count takes it, the admissions' own count does, and the line
/// is full: a request with no key finds no room and takes a ticket. No
/// request is asked between the two sends: a line that a request finds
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

    let first = ask(Some(&keyed), None).expect("the line has room for two");
    let _first = first.guard(None);
    let kept = ask(Some(&keyed), None).expect("the key's pin places its next request");
    assert_eq!(kept.url(), first.url(), "the pin's worker, not the turn's");
    let _kept = kept.guard(None);

    let hold = RequestHold::default();
    assert!(ask(None, Some(&hold)).is_err());
    assert!(hold.waits(), "the kept request's send is counted");
}
