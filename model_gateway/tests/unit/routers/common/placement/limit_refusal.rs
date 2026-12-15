//! What the gateway answers a request that a limit of the policy spec in
//! force refused. The engine sheds such a request under the name
//! `admission-limit`, with a retry hint. Each case of an answer hands a
//! judge the engine's answer as given and reads what the judge makes of
//! it. The cases behind them run an engine under a limit of a spec. They
//! check the charge for a pair that waits for a prefill slot, the status
//! and headers of a refusal, the amount its message names and when a
//! plain request needs only one pick.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::StatusCode;
use smg_grand_central::{
    document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec, SpecError},
    engine::ADMISSION_LIMIT,
};
use smg_worker::test_support::{worker_with_model_aliases, RefusedEngine};

use super::{
    hold::limited_spec,
    tests::{engine_on, http_registry, one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    app_context::testing::create_test_app_context,
    config::types::{PolicyConfig, RouterConfig},
    middleware::{test_support::json_of, TenantRequestMeta},
    routers::{
        common::{
            prefill_admission::{acquire_prefill, PrefillAdmission},
            retry::is_retryable_response,
        },
        grpc::backend_client::BasicWorkerBuilder,
        pd_router::PDRouter,
        router::Router,
        RouterTrait,
    },
    tenant::TenantKey,
};

/// The engine's shed for `reason` under `name`, with the hint `secs`.
fn shed(reason: ShedReason, name: &'static str, secs: u16) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: secs,
        side: None,
    }
}

/// A limit's refusal, with the hint `secs`.
fn limited(secs: u16) -> Unplaced {
    shed(ShedReason::FlowLimit, ADMISSION_LIMIT, secs)
}

/// The answer a verdict carries for a limit's refusal.
fn answer(verdict: PlacementFailure) -> Response {
    match verdict {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    }
}

/// The hint an answer sends as its `Retry-After`.
pub(super) fn hint(answer: &Response) -> Option<&str> {
    let sent = answer.headers().get(RETRY_AFTER)?;
    Some(sent.to_str().expect("a number"))
}

/// What a single route answers the engine's `unplaced` over a pool one
/// regular worker serves: neither empty nor shed.
fn single(unplaced: &Unplaced) -> PlacementFailure {
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let pool = RoutingPool::GrpcPipelineRegular;
    single_failure(&registry, MODEL, pool, None, SingleMiss::of(unplaced))
}

/// A single request a limit refused is answered 429 under the limit's own
/// code, with the engine's hint as `Retry-After`. The answer ends the
/// gateway's own retries, which a 429 with no mark does not: a retry would
/// pass the limit unjudged.
#[test]
fn a_single_request_a_limit_refused_is_answered_429_with_the_hint() {
    let answer = answer(single(&limited(7)));
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&answer);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert_eq!(hint(&answer), Some("7"));
    assert!(
        !is_retryable_response(&answer),
        "the answer ends the retries"
    );
    let plain = error::too_many_requests("a-code", "a 429 with no mark");
    assert!(
        is_retryable_response(&plain),
        "a 429 with no mark is retried"
    );
}

/// A hint of zero says that no retry helps: the answer sends no
/// `Retry-After`.
#[test]
fn a_limit_no_retry_passes_sends_no_retry_after() {
    let answer = answer(single(&limited(0)));
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(hint(&answer), None);
}

/// A model nobody serves keeps its answer, whatever the engine says.
#[test]
fn a_pool_nobody_is_in_keeps_its_answer_under_a_limits_refusal() {
    let nobody = WorkerRegistry::new();
    let pool = RoutingPool::GrpcPipelineRegular;
    let miss = SingleMiss::of(&limited(7));
    let verdict = single_failure(&nobody, MODEL, pool, None, miss);
    assert!(
        matches!(verdict, PlacementFailure::NoCandidates),
        "{verdict:?}"
    );
}

/// The name decides. The same reason under a stage's name is no limit's
/// refusal: it is answered as a shed under that name was before.
#[test]
fn the_same_reason_under_another_name_is_answered_as_before() {
    let other = shed(ShedReason::FlowLimit, "has-room", 7);
    assert_eq!(SingleMiss::of(&other), SingleMiss::Shed("has-room"));
    let verdict = single(&other);
    assert!(
        matches!(verdict, PlacementFailure::ShedUnder("has-room")),
        "{verdict:?}"
    );
}

/// A pair a limit refused is answered the same 429, for no side.
#[test]
fn a_pair_a_limit_refused_is_answered_429_for_no_side() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let refused = limited(3);
    let PairFailure { role, verdict } = *pair_unplaced(
        &registry, &policies, MODEL, &pairs, None, &inputs, &refused, None, None, None,
    );
    assert_eq!(role, WorkerRole::Single);
    let answer = answer(verdict);
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(hint(&answer), Some("3"));
    assert!(
        !is_retryable_response(&answer),
        "the answer ends the retries"
    );
}

/// What the one limit of the admission `batch` counted under the engine
/// of `policies`, as the engine's page of series says it: the requests
/// it passed, and those over it. The page counts the second under `over`:
/// `would-refuse` for a limit that does not enforce, `refused` for one in
/// `enforce`. The page tells each of those two by the amount that had no
/// room, a row an amount the limit states: the count is their sum.
fn counted_as(policies: &PolicyRegistry, over: &str) -> [u64; 2] {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    ["passed", over].map(|result| {
        let row = format!(
            r#"smg_policy_admission_rate_limit_requests_total{{admission="batch",rate_limit="0",result="{result}""#
        );
        let rows: Vec<&str> = page.lines().filter(|line| line.starts_with(&row)).collect();
        assert!(!rows.is_empty(), "the limit's row of {result}: {page}");
        let count = |line: &&str| -> u64 {
            let (_, count) = line.rsplit_once(' ').expect("a row's count");
            count.parse().expect("a count")
        };
        rows.iter().map(count).sum()
    })
}

/// [`counted_as`] for a limit that does not enforce.
pub(super) fn counted(policies: &PolicyRegistry) -> [u64; 2] {
    counted_as(policies, "would-refuse")
}

/// `document` under `limits` ([`limited_spec`]), checked as the engine
/// takes one.
fn limited_by(document: PolicySpec, limits: serde_json::Value) -> AppliedSpec {
    let config = RouterConfig::default();
    config
        .hosted_policy(&limited_spec(document, limits), &config.stage_table(None))
        .expect("the gateway accepts the limits")
}

/// A gateway of one pair whose engine runs the stock pair document under
/// `limits`, the limits of its one admission.
fn pair_under(limits: serde_json::Value) -> (WorkerRegistry, PolicyRegistry) {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    engine_on(&policies, limited_by(document, limits));
    (registry, policies)
}

/// One request's selection as a pair route hands it to the prefill
/// admission: the pair placement under `capacity`, with the route's
/// inputs at that run ([`PlacementInputs::at_run`]).
fn selection<'a>(
    registry: &'a WorkerRegistry,
    policies: &'a PolicyRegistry,
    pairs: &'a PdPairIndex,
) -> impl for<'c> FnMut(Option<&PrefillSelectionContext<'c>>) -> Result<PlacedPair, Box<PairFailure>>
       + Send
       + 'a {
    let mut ran = Runs::default();
    move |capacity| {
        let inputs = PlacementInputs::default().at_run(&mut ran);
        let stated = Stated::nothing;
        select_pair(
            registry, policies, MODEL, pairs, None, capacity, inputs, stated, None,
        )
    }
}

/// A pair that waits for a prefill's slot is charged once, and one that
/// took its limit's last unit is placed when the slot opens. The prefill
/// admission runs a route's selection as the request arrives and again
/// at the queue's head, and each run asks Grand Central. The selection
/// keeps its own word that it ran, so a run behind its first says that it
/// asks again, and the limit counts the request once behind both runs.
/// An ask that says nothing is a new request's.
#[tokio::test]
async fn a_pair_that_waits_for_a_prefills_slot_is_charged_once() {
    let limits = serde_json::json!([{ "by": "admission", "requests_per_minute": 2 }]);
    let (registry, policies) = pair_under(limits);
    let pairs = pairs_of(&registry, &policies);
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let hand_on = |pair: PlacedPair| {
        let (prefill, unsent, count) = pair.prefill.unsent();
        ((prefill, pair.decode), unsent, count)
    };
    let first = acquire_prefill(
        Some(&admission),
        None,
        |pair: &PlacedPair| &pair.prefill,
        selection(&registry, &policies, &pairs),
        hand_on,
    );
    let Ok(held) = first.await else {
        panic!("the first pair is admitted");
    };
    assert_eq!(counted(&policies), [1, 0]);

    // The one prefill is at its limit. The run at the second pair's
    // arrival asks the engine, which charges the limit's last unit and
    // answers the wait, and the pair queues.
    let runs = AtomicUsize::new(0);
    let mut select = selection(&registry, &policies, &pairs);
    let waiting = acquire_prefill(
        Some(&admission),
        None,
        |pair: &PlacedPair| &pair.prefill,
        |capacity| {
            runs.fetch_add(1, Ordering::Relaxed);
            select(capacity)
        },
        hand_on,
    );
    tokio::pin!(waiting);
    assert!(futures::poll!(waiting.as_mut()).is_pending());
    assert_eq!(counted(&policies), [2, 0], "charged at its arrival");

    // The slot opens, and the run at the queue's head asks again.
    drop(held);
    let Ok(second) = waiting.await else {
        panic!("the released prefill takes the pair that waited");
    };
    assert_eq!(
        runs.load(Ordering::Relaxed),
        2,
        "at the arrival and at the head"
    );
    assert_eq!(counted(&policies), [2, 0], "the later run charges nothing");
    drop(second);

    // The word alone decides. The limit's unit comes back in half a
    // minute, so a new request's count is read on either side.
    let ask = |asked_again: bool| {
        let inputs = PlacementInputs {
            asked_again,
            ..Default::default()
        };
        let stated = Stated::nothing;
        let placed = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        assert!(placed.is_ok(), "the pair is placed");
    };
    ask(true);
    assert_eq!(
        counted(&policies),
        [2, 0],
        "an ask that says so charges nothing"
    );
    ask(false);
    let [passed, over] = counted(&policies);
    assert_eq!(passed + over, 3, "and one that says nothing is counted");
}

/// One limit by admission in `enforce`, as a spec writes it: `amount` of
/// `unit` a minute.
fn enforced(unit: &str, amount: u32) -> serde_json::Value {
    serde_json::json!([{ "by": "admission", unit: amount, "mode": "enforce" }])
}

/// A gateway of one regular worker whose engine runs the stock single
/// document under `limits`, the limits of its one admission.
pub(super) fn single_under(limits: serde_json::Value) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    engine_on(&policies, limited_by(document, limits));
    (registry, policies)
}

/// What a single route makes of one request of `gateway` that states
/// `stated`. Its placement asks the engine, and a request the engine
/// places nowhere is judged as every single route judges it
/// ([`single_failure`]).
pub(super) fn single_asked(
    gateway: &(WorkerRegistry, PolicyRegistry),
    stated: impl FnOnce() -> Stated,
) -> Result<Placed, Box<PlacementFailure>> {
    let (registry, policies) = gateway;
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs::default();
    select_single(registry, policies, MODEL, pool, None, inputs, stated)
        .map_err(|miss| Box::new(single_failure(registry, MODEL, pool, None, miss)))
}

/// The 429 of a limit's refusal that `verdict` carries, read for its
/// status, its code and its end of the gateway's own retries.
pub(super) fn refusal(verdict: PlacementFailure) -> Response {
    let answer = answer(verdict);
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&answer);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert!(
        !is_retryable_response(&answer),
        "the answer ends the retries"
    );
    answer
}

/// The engine itself refuses a single request over a limit in `enforce`.
/// One request a minute passes: the first is placed, and the route answers
/// the second the limit's 429, with the seconds until the limit has room
/// as its `Retry-After`, a minute at the most.
#[test]
fn a_single_request_over_its_budget_in_enforce_is_answered_429_with_a_hint() {
    let gateway = single_under(enforced("requests_per_minute", 1));
    let first = single_asked(&gateway, Stated::nothing);
    assert!(first.is_ok(), "the budget has room for one");
    let Err(verdict) = single_asked(&gateway, Stated::nothing) else {
        panic!("the second request is over the budget");
    };
    let answer = refusal(*verdict);
    let secs = hint(&answer).expect("a hint").parse::<u16>();
    let secs = secs.expect("whole seconds");
    assert!((1..=60).contains(&secs), "{secs}");
    assert_eq!(counted_as(&gateway.1, "refused"), [1, 1]);
}

/// A request larger than a limit's whole budget is refused for good: no
/// wait gives the limit that room, and the answer says so by sending no
/// `Retry-After`. The limit takes four tokens a minute. A body of five is
/// refused and charges nothing, so a body of four then passes.
#[test]
fn a_request_larger_than_a_whole_budget_is_answered_429_with_no_hint() {
    let gateway = single_under(enforced("tokens_per_minute", 4));
    let Err(verdict) = single_asked(&gateway, || Stated::nothing().sized(5)) else {
        panic!("the body asks more than the whole budget");
    };
    assert_eq!(hint(&refusal(*verdict)), None);
    let fits = single_asked(&gateway, || Stated::nothing().sized(4));
    assert!(fits.is_ok(), "a body of the whole budget passes");
}

#[test]
fn a_refusal_block_cannot_set_headers_owned_by_the_gateway() {
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    for header in [
        "x-smg-error-code",
        "x-request-id",
        "request-id",
        "x-smg-preempted",
        "x-smg-parser",
        "x-smg-routed-worker-id",
        "x-smg-cache-trace",
        "x-smg-priority",
        "traceparent",
        "tracestate",
        "access-control-allow-origin",
        "access-control-expose-headers",
    ] {
        for field in ["rate_limits[1]", "scheduler"] {
            let mut spec = serde_json::to_value(hold::holding_spec(1000, false)).expect("a spec");
            let admission = &mut spec["admissions"]["batch"];
            admission["rate_limits"] = serde_json::json!([
                { "requests_per_minute": 60, "mode": "enforce" },
                { "tokens_per_minute": 600, "mode": "enforce" }
            ]);
            let place = if field == "scheduler" {
                &mut admission["scheduler"]
            } else {
                &mut admission["rate_limits"][1]
            };
            place["refusal"]["headers"][header] = "other".into();
            let mut document: PolicySpec = serde_json::from_value(spec).expect("a policy spec");
            let error = config.hosted_policy(&document, &stages).err();
            let Some(SpecError::BadField { path, value, .. }) = error else {
                panic!("expected a reserved header, got {error:?}");
            };
            assert_eq!(path, format!("admissions.batch.{field}.refusal.headers"));
            assert_eq!(value, header);
            document.bindings[0].admission = None;
            assert!(config.hosted_policy(&document, &stages).is_ok());
        }
    }
}

#[tokio::test]
async fn a_rate_limit_uses_its_refusal_block_and_names_the_amount() {
    let headers = serde_json::json!({ "x-busy": "tokens", "x-site": "east" });
    let forbidden = serde_json::json!({ "status": 403, "headers": headers });
    let headers_only = serde_json::json!({ "headers": headers });
    for (refusal, status, kind) in [
        (forbidden, StatusCode::FORBIDDEN, "permission_error"),
        (
            headers_only,
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
        ),
    ] {
        let mut limits = enforced("tokens_per_minute", 4);
        limits[0]["refusal"] = refusal;
        let gateway = single_under(limits);
        let Err(verdict) = single_asked(&gateway, || Stated::nothing().sized(5)) else {
            panic!("five tokens exceed the whole budget");
        };
        let reply = answer(*verdict);
        let code = "policy_rate_limit_exceeded";
        assert_eq!(hold::read(&reply), (status, code, None));
        assert_eq!(reply.headers()["x-busy"], "tokens");
        assert_eq!(reply.headers()["x-site"], "east");
        let body = json_of(reply).await;
        assert_eq!(body["error"]["type"], kind);
        assert_eq!(body["error"]["code"], code);
        assert_eq!(
            body["error"]["message"],
            "A rate limit of the policy spec in force refused this request: no room in its tokens"
        );
    }
}

/// A limit's 429 says the amount that the request's refusal names: the
/// first that had no room, by the word a limit's series labels it by. The
/// status, the code and the end of the retries stand as they were. The
/// engine names the amount for a single request and for a pair. An answer
/// made of a refusal that names no amount keeps the message it had.
#[tokio::test]
async fn a_limits_429_says_the_amount_that_had_no_room() {
    let said = "A rate limit of the policy spec in force refused this request";
    let message = |answer: Response| async {
        let body = json_of(answer).await;
        body["error"]["message"].as_str().map(str::to_owned)
    };
    // One request a minute: the second request finds no room in the requests.
    let gateway = single_under(enforced("requests_per_minute", 1));
    assert!(single_asked(&gateway, Stated::nothing).is_ok());
    let Err(verdict) = single_asked(&gateway, Stated::nothing) else {
        panic!("the second request is over the budget");
    };
    let of_requests = format!("{said}: no room in its requests");
    assert_eq!(message(refusal(*verdict)).await, Some(of_requests.clone()));

    // Four tokens a minute: a body of five finds no room in the tokens.
    let gateway = single_under(enforced("tokens_per_minute", 4));
    let Err(verdict) = single_asked(&gateway, || Stated::nothing().sized(5)) else {
        panic!("the body asks more than the whole budget");
    };
    let of_tokens = format!("{said}: no room in its tokens");
    assert_eq!(message(refusal(*verdict)).await, Some(of_tokens));

    // A pair over its admission's one request a minute.
    let (registry, policies) = pair_under(enforced("requests_per_minute", 1));
    let pairs = pairs_of(&registry, &policies);
    let asked = || {
        let (inputs, stated) = (PlacementInputs::default(), Stated::nothing);
        select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        )
    };
    assert!(asked().is_ok(), "the budget has room for one pair");
    let Err(failure) = asked() else {
        panic!("the second pair is over the budget");
    };
    assert_eq!(message(refusal(failure.verdict)).await, Some(of_requests));

    // The engine's answer alone names no amount: the message stands.
    let unnamed = answer(single(&limited(7)));
    assert_eq!(message(unnamed).await, Some(said.to_owned()));
}

/// A gateway of two regular workers whose engine runs the stock single
/// document, whose one profile takes turns: under `limits`, the limits of
/// its one admission, or under no admission.
fn turns_under(limits: Option<serde_json::Value>) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let spec = match limits {
        Some(limits) => limited_by(document, limits),
        None => AppliedSpec::validate(&document).expect("a valid document"),
    };
    engine_on(&policies, spec);
    (registry, policies)
}

/// Asserts that the four placements whose workers `urls` names, in their
/// order, took the rotation's turns over the two workers.
fn took_turns<'a>(urls: impl Iterator<Item = &'a str>) {
    let turns: Vec<_> = urls.collect();
    assert_ne!(turns[0], turns[1], "{turns:?}");
    assert_eq!(turns[..2], turns[2..], "the rotation's turns: {turns:?}");
}

/// A limit of tokens beside a pick keeps a plain single request its turn
/// of the rotation. The stock document's one profile takes turns, and its
/// binding's admission states a rate limit in `enforce` and no load limit: four
/// tokens a minute. Such a limit is trued up at a request's end, so no
/// pick is charged ahead of it: the engine makes each request and charges
/// it at its whole decision. The requests the limit passes take the
/// rotation's turns over the two workers, as the same requests do through
/// a gateway under no admission, and unlike those their placements tell
/// the engine their end, which trues the limit up.
///
/// A body over the whole budget is refused for good, and a body over what
/// is left is refused with a hint. Neither takes a turn of the list: the
/// request behind each goes to the worker whose turn it is. The limit
/// counts each request it passed once, and each refusal once.
#[test]
fn a_limit_beside_a_pick_leaves_a_request_to_the_rotations_turn() {
    let limited = turns_under(Some(enforced("tokens_per_minute", 4)));
    let free = turns_under(None);
    let asked = |gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32| {
        single_asked(gateway, || Stated::nothing().sized(tokens))
            .map(|placed| (placed.worker().url().to_owned(), placed.tells_end()))
    };
    let (mut here, mut there) = (Vec::new(), Vec::new());
    for (tokens, passes) in [
        (1, true),
        (5, false),
        (1, true),
        (1, true),
        (2, false),
        (1, true),
    ] {
        if passes {
            here.push(asked(&limited, tokens).expect("the budget has room"));
            there.push(asked(&free, tokens).expect("no limit stands"));
        } else {
            let Err(verdict) = asked(&limited, tokens) else {
                panic!("a body of {tokens} is over the budget");
            };
            let answer = refusal(*verdict);
            assert_eq!(hint(&answer).is_some(), tokens <= 4, "{tokens}");
        }
    }
    for placed in [&here, &there] {
        took_turns(placed.iter().map(|(url, _)| url.as_str()));
    }
    let ends = |placed: &[(String, bool)]| placed.iter().map(|(_, end)| *end).collect::<Vec<_>>();
    let told = (ends(&here), ends(&there));
    assert_eq!(told, (vec![true; 4], vec![false; 4]), "a limit of tokens");
    let counted = counted_as(&limited.1, "refused");
    assert_eq!(counted, [4, 2], "one count a request passed and a refusal");
}

/// The key a route counts a request under where its placement names no
/// routing value.
const ROUTES_KEY: &str = "the route's own key";

/// The id each request of [`turns_beside`] states.
const OWN_ID: &str = "conversation-1";

/// A gateway of two regular workers whose engine runs the stock single
/// document beside another model's place: under `limits`, the limits of
/// its one admission, or under no admission. The stock profile takes
/// turns, and the view reads a request's own id as its routing key.
/// Ahead of it stands another model's binding under the stock profile
/// `beside`, which names no admission.
fn turns_beside(
    beside: &str,
    limits: Option<serde_json::Value>,
) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[
        ("http://w:1", WorkerType::Regular, None),
        ("http://w:2", WorkerType::Regular, None),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
    let mut source = KeySourceSpec::default();
    source.rid = true;
    document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
    if let Some(limits) = limits {
        document = limited_spec(document, limits);
    }
    let other = PolicySpec::preset(beside).expect("a stock preset");
    document.profiles.extend(other.profiles);
    let mut ahead = document.bindings[0].clone();
    ahead.matcher.model = "another-model".into();
    ahead.profile = Some(beside.into());
    ahead.admission = None;
    document.bindings.insert(0, ahead);
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&policies, spec);
    (registry, policies)
}

/// What a single route makes of one request of a gateway of
/// [`turns_beside`] that states its own id and `stated`: its placement's
/// worker, whether it keeps the engine's side, and what its guard counts
/// under the request's own id and under the route's own key.
fn asked_beside(
    gateway: &(WorkerRegistry, PolicyRegistry),
    stated: impl FnOnce() -> Stated,
) -> Result<(String, bool, (usize, usize)), Box<PlacementFailure>> {
    let (registry, policies) = gateway;
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs {
        rid: Some(OWN_ID),
        ..Default::default()
    };
    select_single(registry, policies, MODEL, pool, None, inputs, stated)
        .map(|placed| {
            let guard = placed.guard(Some(ROUTES_KEY));
            let under = |key: &str| placed.worker().routing_key_inflight(key);
            let counts = (under(OWN_ID), under(ROUTES_KEY));
            drop(guard);
            (placed.worker().url().to_owned(), placed.tells_end(), counts)
        })
        .map_err(|miss| Box::new(single_failure(registry, MODEL, pool, None, miss)))
}

/// What the two cases below read of the gateways of [`turns_beside`] whose
/// other place stands under the stock profile `beside`. The model's own
/// binding states a rate limit in `enforce` and no load limit: four
/// requests a minute. A limit of requests owes a request's end nothing, so
/// its charge stands ahead of a pick. The four requests the limit passes
/// take the rotation's turns over the two workers, as four requests do
/// under no admission. Each placement keeps the engine's side of its
/// request, under the limit as under none.
///
/// One pick reads no fact of a request, so its placement names no routing
/// value: the route's guard counts each request under the route's own key,
/// not under the id the view reads. A whole decision names that id.
///
/// The two requests behind the four are over the budget, and each is
/// refused with a hint. The limit counts each request it passed once, and
/// each refusal once.
fn picked_beside(beside: &str) {
    let limited = turns_beside(beside, Some(enforced("requests_per_minute", 4)));
    let free = turns_beside(beside, None);
    let asked = |gateway| asked_beside(gateway, Stated::nothing);
    for gateway in [&limited, &free] {
        let placed = (0..4).map(|_| asked(gateway).expect("room for four requests"));
        let placed: Vec<_> = placed.collect();
        took_turns(placed.iter().map(|(url, ..)| url.as_str()));
        for (_, keeps_side, counts) in &placed {
            assert!(*keeps_side, "the engine is owed a word of the request");
            assert_eq!(*counts, (0, 1), "a pick names no routing value");
        }
    }
    for _ in 0..2 {
        let Err(verdict) = asked(&limited) else {
            panic!("the budget is spent");
        };
        let answer = refusal(*verdict);
        assert!(
            hint(&answer).is_some(),
            "the seconds until the limit has room"
        );
    }
    let counted = counted_as(&limited.1, "refused");
    assert_eq!(counted, [4, 2], "one count a request passed and a refusal");
}

/// A limit beside a stage that hears leases leaves a plain single request
/// to one pick too. Another model's place stands under the stock `bucket`,
/// whose stage hears each lease's issue and its dispatch. So the engine
/// notes each pick with a lease, and the pick's placement keeps that lease
/// ([`picked_beside`]).
#[test]
fn a_limit_beside_a_stage_that_hears_leases_places_a_request_by_one_pick() {
    picked_beside("bucket");
}

/// And so does a limit beside a count of sends. Another model's place
/// stands under the stock `least_load`, whose count of sends the engine
/// feeds at each dispatch, and no stage of the spec hears a lease. A pick
/// then holds no lease: its placement owes the engine its send, which the
/// count takes ([`picked_beside`]).
#[test]
fn a_limit_beside_a_count_of_sends_places_a_request_by_one_pick() {
    picked_beside("least_load");
}

/// What the two cases below read of the gateways of [`turns_beside`] whose
/// other place stands under the stock profile `beside`. The model's own
/// binding states a rate limit in `enforce` and no load limit: four tokens
/// a minute. Such a limit is trued up at a request's end, so no pick is
/// charged ahead of it: the engine makes each request and charges it at its
/// whole decision.
///
/// The four bodies of one token that the limit passes take the rotation's
/// turns, and each placement keeps the engine's side of its request. A
/// whole decision names the id the view reads, so the route's guard counts
/// each request under that id and not under the route's own key. Under no
/// admission the same bodies go by one pick, which names no routing value.
///
/// A fifth body is over what is left, and is refused with a hint. The
/// limit counts each request it passed once, and the refusal once.
fn whole_beside(beside: &str) {
    let limited = turns_beside(beside, Some(enforced("tokens_per_minute", 4)));
    let free = turns_beside(beside, None);
    let asked = |gateway| asked_beside(gateway, || Stated::nothing().sized(1));
    for (gateway, counts) in [(&limited, (1, 0)), (&free, (0, 1))] {
        let placed = (0..4).map(|_| asked(gateway).expect("room for four bodies"));
        let placed: Vec<_> = placed.collect();
        took_turns(placed.iter().map(|(url, ..)| url.as_str()));
        for (_, keeps_side, under) in &placed {
            assert!(*keeps_side, "the engine is owed a word of the request");
            assert_eq!(*under, counts, "its own id, then the route's key");
        }
    }
    let Err(verdict) = asked(&limited) else {
        panic!("the budget is spent");
    };
    let answer = refusal(*verdict);
    assert!(
        hint(&answer).is_some(),
        "the seconds until the limit has room"
    );
    let counted = counted_as(&limited.1, "refused");
    assert_eq!(counted, [4, 1], "one count a request passed and a refusal");
}

/// A limit of tokens beside a stage that hears leases leaves a plain
/// single request no pick: the request takes its whole decision. Another
/// model's place stands under the stock `bucket`, whose stage hears each
/// lease's issue and its dispatch ([`whole_beside`]).
#[test]
fn a_limit_of_tokens_beside_a_stage_that_hears_leases_takes_a_whole_decision() {
    whole_beside("bucket");
}

/// And so does a limit of tokens beside a count of sends. Another model's
/// place stands under the stock `least_load`, whose count of sends the
/// engine feeds at each dispatch ([`whole_beside`]).
#[test]
fn a_limit_of_tokens_beside_a_count_of_sends_takes_a_whole_decision() {
    whole_beside("least_load");
}

/// Under a limit in `enforce` a pair that waits for a prefill's slot is
/// not refused by its own charge. Two requests a minute pass, and the
/// second pair takes the last unit as it arrives. The run at the queue's
/// head says that it asks again, so the engine neither charges nor refuses
/// it, and the pair is placed. A pair that arrives then is a new
/// request's: it is over the budget, and is answered the limit's 429 for
/// no side.
#[tokio::test]
async fn a_pair_that_waits_for_a_prefills_slot_is_not_refused_under_enforce() {
    let (registry, policies) = pair_under(enforced("requests_per_minute", 2));
    let pairs = pairs_of(&registry, &policies);
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let hand_on = |pair: PlacedPair| {
        let (prefill, unsent, count) = pair.prefill.unsent();
        ((prefill, pair.decode), unsent, count)
    };
    let admitted = || {
        acquire_prefill(
            Some(&admission),
            None,
            |pair: &PlacedPair| &pair.prefill,
            selection(&registry, &policies, &pairs),
            hand_on,
        )
    };
    let Ok(held) = admitted().await else {
        panic!("the first pair is admitted");
    };
    let waiting = admitted();
    tokio::pin!(waiting);
    assert!(futures::poll!(waiting.as_mut()).is_pending());
    let spent = [2, 0];
    assert_eq!(
        counted_as(&policies, "refused"),
        spent,
        "charged as it arrives"
    );

    // The slot opens, and the run at the queue's head asks again with the
    // budget spent.
    drop(held);
    let Ok(second) = waiting.await else {
        panic!("the pair that waited is placed: its own charge does not refuse it");
    };
    assert_eq!(
        counted_as(&policies, "refused"),
        spent,
        "the later run is not judged"
    );
    drop(second);

    let inputs = PlacementInputs::default();
    let stated = Stated::nothing;
    let late = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    let Err(failure) = late else {
        panic!("a new pair is over the budget");
    };
    let PairFailure { role, verdict } = *failure;
    assert_eq!(role, WorkerRole::Single);
    let answer = refusal(verdict);
    assert!(
        hint(&answer).is_some(),
        "the seconds until the limit has room"
    );
    assert_eq!(counted_as(&policies, "refused"), [2, 1]);
}

/// The engine's shed as saturated is the overload refusal over a pool in
/// which no worker flags itself overloaded, with the shed flag off.
#[test]
fn an_overload_refusal_does_not_need_a_worker_flag() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
    let saturated = SingleMiss::of(&shed(ShedReason::Saturated, "has-capacity", 1));
    let refusal = match miss_failure(saturated, pool.as_slice(), MODEL, false) {
        PlacementFailure::AllOverloaded(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(refusal.headers().contains_key("retry-after"));
}

fn refusing_profile() -> PolicySpec {
    serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {
            "filter": ["healthy", {"has-capacity": {"refuse_when_all_overloaded": true}}],
            "pick": "round-robin"
        }},
        "bindings": [{"profile": "p"}]
    }))
    .expect("a policy spec")
}

#[tokio::test]
async fn a_streamed_overload_refusal_spends_one_request_and_never_returns_the_body() {
    use axum::{body::Body, http::Request};

    use crate::app_context::testing::app_context_for_tests;

    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let url = "http://127.0.0.1:9711";
    let registry = Arc::new(http_registry(&[url]));
    let worker = registry.get_by_url(url).expect("one worker");
    assert!(registry.set_worker_overloaded(&worker, true));
    let app = app_context_for_tests(config, registry);
    let spec = limited_by(refusing_profile(), enforced("requests_per_minute", 1));
    engine_on(&app.policy_registry, spec);
    let router = Router::new(&app).await.expect("the router");
    for (status, code, charges) in [
        (
            StatusCode::SERVICE_UNAVAILABLE,
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            [1, 0],
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            POLICY_RATE_LIMIT_CODE,
            [1, 1],
        ),
    ] {
        let request = Request::post("/generate")
            .header("content-length", "2")
            .body(Body::from("{}"))
            .expect("a streamable body");
        let response = router
            .route_streaming_request(request, "/generate", false)
            .await
            .expect("the first placement answered the request");
        assert_eq!(response.status(), status);
        assert_eq!(error::extract_error_code_from_response(&response), code);
        assert!(hint(&response).is_some());
        assert_eq!(counted_as(&app.policy_registry, "refused"), charges);
    }
}

#[tokio::test]
async fn a_token_count_records_a_shed_only_when_the_route_returns_it() {
    let app = create_test_app_context();
    let registry = &app.worker_registry;
    for (url, role) in [
        ("http://127.0.0.1:9710", WorkerType::Prefill),
        ("http://127.0.0.1:9711", WorkerType::Regular),
    ] {
        let worker = worker_with_model_aliases(url, MODEL, &[], role);
        registry.register(Arc::clone(&worker)).expect("registered");
        assert!(registry.set_worker_overloaded(&worker, true));
    }
    engine_on(
        &app.policy_registry,
        AppliedSpec::validate(&refusing_profile()).expect("a refusing profile"),
    );
    let pair = PDRouter::new(&app).await.expect("the pair router");
    let single = Router::new(&app).await.expect("the single router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let overloaded = overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE;
    let routes: [(&dyn RouterTrait, &str, bool); 2] = [
        (&pair, "no_prefill_servers", false),
        (&single, overloaded, true),
    ];
    for (router, code, shed) in routes {
        let body = serde_json::from_value(serde_json::json!({
            "model": MODEL, "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("a token count");
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = router
            .route_messages_count_tokens(None, &tenant, body, MODEL)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error::extract_error_code_from_response(&response), code);
        assert_eq!(hint(&response).is_some(), shed);
        let series = r#"smg_worker_overload_shed_total{stage="selection"} "#;
        let page = recorder.handle().render();
        let count = page.lines().find_map(|line| line.strip_prefix(series));
        assert_eq!(count.unwrap_or("0"), if shed { "1" } else { "0" }, "{code}");
    }
}

/// Rows: the engine's side, whether the request may use the prefill and the decode, the role.
#[test]
fn a_saturated_pair_is_refused_for_overload_only_where_both_sides_take_the_request() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    assert!(!refuses_overloaded(&shed(
        ShedReason::NoEndpoints,
        "healthy",
        1
    )));
    for (side, takes, expected) in [
        (Some(PairSide::Prefill), [true, false], WorkerRole::Decode),
        (Some(PairSide::Decode), [false, true], WorkerRole::Prefill),
        (Some(PairSide::Prefill), [true, true], WorkerRole::Prefill),
        (Some(PairSide::Decode), [true, true], WorkerRole::Decode),
        (None, [true, true], WorkerRole::Decode),
    ] {
        let reads = AtomicUsize::new(0);
        let filter = |worker: &dyn Worker| {
            reads.fetch_add(1, Ordering::Relaxed);
            takes[usize::from(worker.worker_type() == &WorkerType::Decode)]
        };
        let inputs = PlacementInputs {
            candidate_filter: Some(&filter),
            ..PlacementInputs::default()
        };
        let saturated = Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: "not-overloaded",
            retry_after_secs: 1,
            side,
        };
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let PairFailure { role, verdict } = *pair_unplaced(
            &registry, &policies, MODEL, &pairs, None, &inputs, &saturated, None, None, None,
        );
        assert_eq!(role, expected, "{takes:?}");
        let page = recorder.handle().render();
        let counted = page
            .lines()
            .any(|line| line.starts_with("smg_worker_overload_shed_total"));
        match verdict {
            PlacementFailure::AllOverloaded(refusal) if takes == [true, true] => {
                assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
                assert!(hint(&refusal).is_some());
                assert!(counted);
                assert_eq!(reads.load(Ordering::Relaxed), 2, "one worker of each side");
            }
            PlacementFailure::ShedUnder(_) if takes != [true, true] => assert!(!counted),
            other => panic!("{takes:?}: {other:?}"),
        }
    }
}

/// A side refused whole by its workers' certificates is a lasting gap, as a
/// side with no worker the request may use is. A pair the engine shed as
/// saturated is answered 503 `no_trusted_workers` for that side, and no
/// overload shed is counted. The side's worker stands as the rules leave
/// it, out of service. Or it is ready still, in the moment before it is
/// taken out, and over.
///
/// The answer is the refused side's whatever the other side's state and
/// whichever side the engine named. The role a miss is judged for by the
/// sides' availability is not always that side's: with a refused prefill
/// that is ready still, it is the decode's, and with a decode out of
/// service beside a prefill that is over, the prefill's.
#[test]
fn a_saturated_pair_with_a_side_refused_whole_is_answered_no_trusted_workers() {
    use openai_protocol::worker::WorkerStatus;

    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let sides = [
        ("grpc://p:1", "grpc://d:1", WorkerRole::Prefill),
        ("grpc://d:1", "grpc://p:1", WorkerRole::Decode),
    ];
    let named = [None, Some(PairSide::Prefill), Some(PairSide::Decode)];
    for (url, other, role) in sides {
        for (ready, other_over, side) in [false, true]
            .into_iter()
            .flat_map(|ready| [false, true].map(|over| (ready, over)))
            .flat_map(|(ready, over)| named.map(|side| (ready, over, side)))
        {
            let registry = one_pair();
            let standing = registry.get_by_url(url).expect("one worker");
            let refused = BasicWorkerBuilder::carrying(&standing).engine_connection(RefusedEngine);
            registry.register_or_replace(Arc::new(refused.build()));
            let worker = registry
                .get_by_url(url)
                .expect("the worker laid in its place");
            worker.set_status(if ready {
                WorkerStatus::Ready
            } else {
                WorkerStatus::NotReady
            });
            registry.set_worker_overloaded(&worker, ready);
            let trusted = registry.get_by_url(other).expect("the other side's worker");
            registry.set_worker_overloaded(&trusted, other_over);
            let pairs = pairs_of(&registry, &policies);
            let saturated = Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                retry_after_secs: 1,
                side,
            };
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let inputs = PlacementInputs::default();
            let PairFailure {
                role: answered,
                verdict,
            } = *pair_unplaced(
                &registry, &policies, MODEL, &pairs, None, &inputs, &saturated, None, None, None,
            );
            let case = format!("{url}, ready={ready}, other over={other_over}, {side:?}");
            let PlacementFailure::Refused(refusal) = verdict else {
                panic!("{case}: {verdict:?}");
            };
            assert_eq!(answered, role, "{case}");
            assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE, "{case}");
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                NO_TRUSTED_WORKERS_CODE,
                "{case}"
            );
            let page = recorder.handle().render();
            assert!(
                !page.contains("smg_worker_overload_shed_total"),
                "{case}: an overload shed was counted"
            );
        }
    }
}
