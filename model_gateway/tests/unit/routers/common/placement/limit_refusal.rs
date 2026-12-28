use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::StatusCode;
use smg_grand_central::{
    document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec, SpecError},
    engine::ADMISSION_LIMIT,
};
use smg_worker::test_support::worker_with_model_aliases;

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
        pd_router::PDRouter,
        router::Router,
        RouterTrait,
    },
    tenant::TenantKey,
};

fn shed(reason: ShedReason, name: &'static str, secs: u16) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: secs,
        side: None,
    }
}

fn limited(secs: u16) -> Unplaced {
    shed(ShedReason::FlowLimit, ADMISSION_LIMIT, secs)
}

fn answer(verdict: PlacementFailure) -> Response {
    match verdict {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    }
}

pub(super) fn hint(answer: &Response) -> Option<&str> {
    let sent = answer.headers().get(RETRY_AFTER)?;
    Some(sent.to_str().expect("a number"))
}

fn single(unplaced: &Unplaced) -> PlacementFailure {
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let pool = RoutingPool::GrpcPipelineRegular;
    single_failure(&registry, MODEL, pool, None, SingleMiss::of(unplaced))
}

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

/// A hint of zero says that no retry helps: the answer sends no `Retry-After`.
#[test]
fn a_limit_no_retry_passes_sends_no_retry_after() {
    let answer = answer(single(&limited(0)));
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(hint(&answer), None);
}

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

pub(super) fn counted(policies: &PolicyRegistry) -> [u64; 2] {
    counted_as(policies, "would-refuse")
}

fn limited_by(document: PolicySpec, limits: serde_json::Value) -> AppliedSpec {
    let config = RouterConfig::default();
    config
        .hosted_policy(&limited_spec(document, limits), &config.stage_table(None))
        .expect("the gateway accepts the limits")
}

fn pair_under(limits: serde_json::Value) -> (WorkerRegistry, PolicyRegistry) {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    engine_on(&policies, limited_by(document, limits));
    (registry, policies)
}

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

fn enforced(unit: &str, amount: u32) -> serde_json::Value {
    serde_json::json!([{ "by": "admission", unit: amount, "mode": "enforce" }])
}

pub(super) fn single_under(limits: serde_json::Value) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    engine_on(&policies, limited_by(document, limits));
    (registry, policies)
}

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
        let mut cap_doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": {
                    "filter": ["healthy", {
                        "has-capacity": {
                            "refuse_when_all_overloaded": true,
                            "refusal": { "headers": { header: "other" } }
                        }
                    }],
                    "pick": "round-robin"
                },
                "plain": { "pick": "round-robin" }
            },
            "bindings": [{ "profile": "p" }]
        }))
        .expect("a policy spec");
        let error = config.hosted_policy(&cap_doc, &stages).err();
        let Some(SpecError::BadField { path, value, .. }) = error else {
            panic!("expected a reserved header on has-capacity, got {error:?}");
        };
        assert_eq!(path, "profiles.p.filter[1].has-capacity.refusal.headers");
        assert_eq!(value, header);
        cap_doc.bindings[0].profile = Some(smg_grand_central::document::ProfileNames::One(
            "plain".to_owned(),
        ));
        assert!(config.hosted_policy(&cap_doc, &stages).is_ok());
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

#[tokio::test]
async fn a_limits_429_says_the_amount_that_had_no_room() {
    let said = "A rate limit of the policy spec in force refused this request";
    let message = |answer: Response| async {
        let body = json_of(answer).await;
        body["error"]["message"].as_str().map(str::to_owned)
    };
    let gateway = single_under(enforced("requests_per_minute", 1));
    assert!(single_asked(&gateway, Stated::nothing).is_ok());
    let Err(verdict) = single_asked(&gateway, Stated::nothing) else {
        panic!("the second request is over the budget");
    };
    let of_requests = format!("{said}: no room in its requests");
    assert_eq!(message(refusal(*verdict)).await, Some(of_requests.clone()));

    let gateway = single_under(enforced("tokens_per_minute", 4));
    let Err(verdict) = single_asked(&gateway, || Stated::nothing().sized(5)) else {
        panic!("the body asks more than the whole budget");
    };
    let of_tokens = format!("{said}: no room in its tokens");
    assert_eq!(message(refusal(*verdict)).await, Some(of_tokens));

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

    let unnamed = answer(single(&limited(7)));
    assert_eq!(message(unnamed).await, Some(said.to_owned()));
}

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

fn took_turns<'a>(urls: impl Iterator<Item = &'a str>) {
    let turns: Vec<_> = urls.collect();
    assert_ne!(turns[0], turns[1], "{turns:?}");
    assert_eq!(turns[..2], turns[2..], "the rotation's turns: {turns:?}");
}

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

const ROUTES_KEY: &str = "the route's own key";

const OWN_ID: &str = "conversation-1";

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

#[test]
fn a_limit_beside_a_stage_that_hears_leases_places_a_request_by_one_pick() {
    picked_beside("bucket");
}

#[test]
fn a_limit_beside_a_count_of_sends_places_a_request_by_one_pick() {
    picked_beside("least_load");
}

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

#[test]
fn a_limit_of_tokens_beside_a_stage_that_hears_leases_takes_a_whole_decision() {
    whole_beside("bucket");
}

#[test]
fn a_limit_of_tokens_beside_a_count_of_sends_takes_a_whole_decision() {
    whole_beside("least_load");
}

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

#[test]
fn an_overload_refusal_does_not_need_a_worker_flag() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
    let saturated = SingleMiss::of(&shed(ShedReason::Saturated, "has-capacity", 1));
    let refusal = match miss_failure(saturated, pool.as_slice(), pool.summary(), MODEL, false) {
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

#[tokio::test]
async fn has_capacity_refusal_sets_custom_status_and_headers_on_single_and_pair() {
    use axum::{body::Body, http::Request};

    use crate::app_context::testing::app_context_for_tests;

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "custom": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-busy": "workers" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "profile": "custom" }]
    }))
    .expect("has-capacity.refusal parses");
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let stages = config.stage_table(None);
    let applied = config
        .hosted_policy(&spec, &stages)
        .expect("gateway validates has-capacity.refusal");
    let url = "http://127.0.0.1:9712";
    let registry = Arc::new(http_registry(&[url]));
    let worker = registry.get_by_url(url).expect("one worker");
    assert!(registry.set_worker_overloaded(&worker, true));
    let app = app_context_for_tests(config, registry);
    engine_on(&app.policy_registry, applied);
    let router = Router::new(&app).await.expect("the router");
    let request = Request::post("/generate")
        .header("content-length", "2")
        .body(Body::from("{}"))
        .expect("a streamable body");
    let response = router
        .route_streaming_request(request, "/generate", false)
        .await
        .expect("the overload refusal answered");
    assert_eq!(response.status(), StatusCode::from_u16(529).unwrap());
    assert_eq!(response.headers()["x-busy"], "workers");
    assert!(hint(&response).is_some());
    assert_eq!(
        error::extract_error_code_from_response(&response),
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );

    let pair_spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "headers_only": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "headers": { "x-busy": "default-503" } }
                    }
                }],
                "pick": "round-robin"
            },
            "prefill_p": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-side": "prefill" } }
                    }
                }],
                "pick": "round-robin"
            },
            "decode_d": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 502, "headers": { "x-side": "decode" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "plan": "pd-pair", "profile": { "prefill": "prefill_p", "decode": "decode_d" } },
            { "match": { "model": MODEL }, "profile": "headers_only" }
        ]
    }))
    .expect("pair spec parses");
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let applied = config
        .hosted_policy(&pair_spec, &stages)
        .expect("pair spec validates");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(&policies, applied);

    let single_reg = http_registry(&["http://127.0.0.1:9713"]);
    let w = single_reg.get_by_url("http://127.0.0.1:9713").unwrap();
    assert!(single_reg.set_worker_overloaded(&w, true));
    let miss = select_single(
        &single_reg,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .expect_err("single overloaded");
    assert!(miss.is_shed());
    let pool = candidates(&single_reg, MODEL, RoutingPool::HttpRegular, None);
    let PlacementFailure::AllOverloaded(resp) =
        miss_failure(miss, pool.as_slice(), pool.summary(), MODEL, false)
    else {
        panic!("expected AllOverloaded");
    };
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers()["x-busy"], "default-503");
    assert!(hint(&resp).is_some());

    let pair_reg = one_pair();
    let pairs = pairs_of(&pair_reg, &policies);
    let prefill = Arc::clone(&pairs.prefill[0]);
    let decode = Arc::clone(&pairs.decode_pool[0]);
    assert!(pair_reg.set_worker_overloaded(&prefill, true));
    let pairs = pairs_of(&pair_reg, &policies);
    let Err(err) = select_pair(
        &pair_reg,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    ) else {
        panic!("prefill overloaded");
    };
    let PlacementFailure::AllOverloaded(resp) = err.verdict else {
        panic!("expected prefill AllOverloaded, got {:?}", err.verdict);
    };
    assert_eq!(resp.status(), StatusCode::from_u16(529).unwrap());
    assert_eq!(resp.headers()["x-side"], "prefill");
    assert!(hint(&resp).is_some());

    assert!(pair_reg.set_worker_overloaded(&prefill, false));
    assert!(pair_reg.set_worker_overloaded(&decode, true));
    let pairs = pairs_of(&pair_reg, &policies);
    let Err(err) = select_pair(
        &pair_reg,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    ) else {
        panic!("decode overloaded");
    };
    let PlacementFailure::AllOverloaded(resp) = err.verdict else {
        panic!("expected decode AllOverloaded, got {:?}", err.verdict);
    };
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(resp.headers()["x-side"], "decode");
    assert!(hint(&resp).is_some());
}

#[tokio::test]
async fn pd_token_count_applies_has_capacity_refusal_status_and_headers() {
    let app = create_test_app_context();
    let worker =
        worker_with_model_aliases("http://127.0.0.1:9714", MODEL, &[], WorkerType::Prefill);
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("registered");
    assert!(app.worker_registry.set_worker_overloaded(&worker, true));
    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill_custom": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-busy": "prefill" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "match": { "model": MODEL }, "profile": "prefill_custom" }]
    }))
    .expect("spec parses");
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let applied = config
        .hosted_policy(&spec, &stages)
        .expect("gateway validates");
    engine_on(&app.policy_registry, applied);
    let pair = PDRouter::new(&app).await.expect("the pair router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = serde_json::from_value(serde_json::json!({
        "model": MODEL, "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("a token count");
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let response = pair
        .route_messages_count_tokens(None, &tenant, body, MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::from_u16(529).unwrap());
    assert_eq!(response.headers()["x-busy"], "prefill");
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_prefill_servers"
    );
    assert!(hint(&response).is_none());
    let series = r#"smg_worker_overload_shed_total{stage="selection"} "#;
    let page = recorder.handle().render();
    let count = page.lines().find_map(|line| line.strip_prefix(series));
    assert_eq!(count.unwrap_or("0"), "0");
}

#[test]
fn pair_unplaced_all_overloaded_prefill_uses_summaries_without_scanning() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:3", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    for url in ["grpc://p:1", "grpc://p:2", "grpc://p:3"] {
        let w = registry.get_by_url(url).expect("registered prefill");
        assert!(w.set_overloaded(true));
    }
    registry.set_overload_shed(true);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let unplaced = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "not-overloaded",
        retry_after_secs: 0,
        side: None,
    };

    let _ = overload::take_selection_overloaded_scan_steps();
    let PairFailure { role, verdict } = *pair_unplaced(
        &registry, &policies, MODEL, &pairs, None, &inputs, &unplaced, None, None, None,
    );
    assert_eq!(role, WorkerRole::Prefill);
    assert!(matches!(verdict, PlacementFailure::AllOverloaded(_)));
    assert_eq!(
        overload::take_selection_overloaded_scan_steps(),
        0,
        "pair_unplaced must short-circuit availability, partner scan, and overload verdict via summaries"
    );
}

#[test]
fn pair_came_free_uses_summaries_without_scanning() {
    use std::time::Duration;

    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
    };
    use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, runtime::PublishedRouting};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let make =
        |url: &str, worker_type: WorkerType, breaker: CircuitBreakerConfig| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(worker_type)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .circuit_breaker_config(breaker)
                    .build(),
            )
        };

    let registry = WorkerRegistry::new();
    let p_open = make(
        "grpc://p:1",
        WorkerType::Prefill,
        CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..Default::default()
        },
    );
    p_open.set_status(WorkerStatus::Ready);
    p_open.record_circuit_breaker_outcome(false);
    let p_ready = make(
        "grpc://p:2",
        WorkerType::Prefill,
        CircuitBreakerConfig::default(),
    );
    let d_ready = make(
        "grpc://d:1",
        WorkerType::Decode,
        CircuitBreakerConfig::default(),
    );
    registry
        .register(Arc::clone(&p_open))
        .expect("register open prefill");
    registry
        .register(Arc::clone(&p_ready))
        .expect("register ready prefill");
    registry
        .register(Arc::clone(&d_ready))
        .expect("register decode");

    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    assert!(
        Arc::ptr_eq(&pairs.prefill[0], &p_open),
        "open-breaker prefill must be first in pool order"
    );
    let prefill_summary = pairs
        .side_summary(PairSide::Prefill)
        .expect("prefill summary");
    let before = prefill_summary
        .try_snapshot()
        .expect("initial prefill snapshot");
    assert_eq!(before.count(PublishedRouting::Available), 1);
    assert_eq!(before.count(PublishedRouting::Other), 1);

    let inputs = PlacementInputs::default();
    let unplaced = shed(ShedReason::NoEndpoints, "not-overloaded", 0);

    let _ = overload::take_selection_overloaded_scan_steps();
    assert!(pair_came_free(&pairs, None, &inputs, &unplaced));
    assert_eq!(
        overload::take_selection_overloaded_scan_steps(),
        0,
        "unfiltered pair_came_free with available summary must not scan"
    );
    let after = prefill_summary
        .try_snapshot()
        .expect("prefill snapshot after pair_came_free");
    assert_eq!(
        after.count(PublishedRouting::Other),
        1,
        "unfiltered pair_came_free must read summary without calling is_available on prefill[0]"
    );

    p_open.set_status(WorkerStatus::NotReady);
    p_ready.set_status(WorkerStatus::NotReady);
    let _ = overload::take_selection_overloaded_scan_steps();
    assert!(!pair_came_free(&pairs, None, &inputs, &unplaced));
    assert_eq!(
        overload::take_selection_overloaded_scan_steps(),
        0,
        "unfiltered all-NotReady pair_came_free must read summary without scanning"
    );

    p_ready.set_status(WorkerStatus::Ready);
    let reject_prefill = |w: &dyn Worker| w.url() != "grpc://p:2";
    let filtered_prefill = PlacementInputs {
        candidate_filter: Some(&reject_prefill),
        ..PlacementInputs::default()
    };
    let _ = overload::take_selection_overloaded_scan_steps();
    assert!(
        !pair_came_free(&pairs, None, &filtered_prefill, &unplaced),
        "rejecting grpc://p:2 must refuse even with grpc://d:1 eligible"
    );
    assert!(
        overload::take_selection_overloaded_scan_steps() > 0,
        "prefill-filtered pair_came_free must fall back to the live scan"
    );

    let reject_decode = |w: &dyn Worker| w.url() != "grpc://d:1";
    let filtered_decode = PlacementInputs {
        candidate_filter: Some(&reject_decode),
        ..PlacementInputs::default()
    };
    let _ = overload::take_selection_overloaded_scan_steps();
    assert!(
        !pair_came_free(&pairs, None, &filtered_decode, &unplaced),
        "rejecting grpc://d:1 must refuse even with grpc://p:2 eligible"
    );
    assert!(
        overload::take_selection_overloaded_scan_steps() > 0,
        "decode-filtered pair_came_free must fall back to the live scan"
    );

    let accept_ready = |w: &dyn Worker| w.url() != "grpc://p:1";
    let filtered_open = PlacementInputs {
        candidate_filter: Some(&accept_ready),
        ..PlacementInputs::default()
    };
    let _ = overload::take_selection_overloaded_scan_steps();
    assert!(pair_came_free(&pairs, None, &filtered_open, &unplaced));
    assert!(
        overload::take_selection_overloaded_scan_steps() > 0,
        "filtered available pair_came_free must scan live workers"
    );
}

#[test]
fn pair_unplaced_uses_captured_shedding_across_pairs_over_vetoes_and_verdict() {
    use std::sync::atomic::AtomicBool;

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let prefill = registry
        .get_by_url("grpc://p:1")
        .expect("registered prefill");
    assert!(prefill.set_overloaded(true));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    let unplaced = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "binding-label",
        retry_after_secs: 0,
        side: Some(PairSide::Decode),
    };

    registry.set_overload_shed(false);
    let flipped_on = AtomicBool::new(false);
    let flip_on = |_: &dyn Worker| {
        if !flipped_on.swap(true, Ordering::AcqRel) {
            registry.set_overload_shed(true);
        }
        true
    };
    let inputs_on = PlacementInputs {
        candidate_filter: Some(&flip_on),
        ..PlacementInputs::default()
    };
    let PairFailure { role, verdict } = *pair_unplaced(
        &registry, &policies, MODEL, &pairs, None, &inputs_on, &unplaced, None, None, None,
    );
    assert!(flipped_on.load(Ordering::Acquire));
    assert_eq!(
        role,
        WorkerRole::Decode,
        "shedding false->true flip mid-refusal must keep pairs_over_vetoes on captured false"
    );
    assert!(matches!(
        verdict,
        PlacementFailure::ShedUnder("binding-label")
    ));

    registry.set_overload_shed(true);
    let flipped_off = AtomicBool::new(false);
    let flip_off = |_: &dyn Worker| {
        if !flipped_off.swap(true, Ordering::AcqRel) {
            registry.set_overload_shed(false);
        }
        true
    };
    let inputs_off = PlacementInputs {
        candidate_filter: Some(&flip_off),
        ..PlacementInputs::default()
    };
    let PairFailure { role, verdict } = *pair_unplaced(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        &inputs_off,
        &unplaced,
        None,
        None,
        None,
    );
    assert!(flipped_off.load(Ordering::Acquire));
    assert_eq!(
        role,
        WorkerRole::Prefill,
        "shedding true->false flip mid-refusal must keep pairs_over_vetoes on captured true"
    );
    assert!(matches!(verdict, PlacementFailure::AllOverloaded(_)));
}

#[test]
fn a_remote_refusal_block_cannot_overwrite_gateway_owned_headers() {
    use std::cell::Cell;

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PlaceRequest, PublishedList, RefusalBlock, WorkerLists},
        stages::StageRegistry,
    };

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "pick": "round-robin" } },
        "admissions": { "batch": { "rate_limits": [{
            "shared": true,
            "requests_per_minute": 1,
            "mode": "enforce",
            "refusal": {
                "status": 403,
                "headers": {
                    "x-busy": "remote",
                    "x-smg-error-code": "spoof",
                    "x-request-id": "spoof",
                    "traceparent": "00-spoof",
                    "access-control-allow-origin": "*"
                }
            }
        }] } },
        "bindings": [{ "profile": "p", "admission": "batch" }]
    }))
    .expect("spec");
    let catalog = StageRegistry::builtin().answering_refusal_blocks();
    let applied =
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates without gw judge");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let registry = http_registry(&["http://127.0.0.1:9180"]);
    let pool: Arc<[Arc<dyn Worker>]> = registry
        .get_workers_filtered(Some(MODEL), None, None, None, false)
        .into();
    let workers = PublishedList::new(pool);
    let kept: Cell<Option<RefusalBlock>> = Cell::new(None);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(workers.lent()));
    req.refusal_block_kept = Some(&kept);
    drop(engine.place(&req).expect("first request passes"));
    assert!(engine.place(&req).is_err(), "second request hits limit");
    let block = req.refusal_block().expect("limit refusal block");

    let details = RefusalDetails {
        amount: None,
        block: Some(block.clone()),
    };
    let rate = rate_limited(NonZeroU16::new(5), Some(&details));
    assert_eq!(rate.status(), StatusCode::FORBIDDEN);
    assert_eq!(rate.headers()["x-busy"], "remote");
    assert_eq!(rate.headers()["x-smg-error-code"], POLICY_RATE_LIMIT_CODE);
    assert_eq!(rate.headers().get_all("x-smg-error-code").iter().count(), 1);
    assert!(rate.headers().get("x-request-id").is_none());
    assert!(rate.headers().get("traceparent").is_none());
    assert!(rate.headers().get("access-control-allow-origin").is_none());

    let shed = overload::selection_shed_with(MODEL, Some(&block));
    assert_eq!(shed.status(), StatusCode::FORBIDDEN);
    assert_eq!(shed.headers()["x-busy"], "remote");
    assert_eq!(
        shed.headers()["x-smg-error-code"],
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );
    assert_eq!(shed.headers().get_all("x-smg-error-code").iter().count(), 1);
    assert!(shed.headers().get("x-request-id").is_none());
    assert!(shed.headers().get("traceparent").is_none());
    assert!(shed.headers().get("access-control-allow-origin").is_none());
}

#[tokio::test]
async fn pd_token_count_overload_strips_gateway_owned_headers_from_remote_refusal_block() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        stages::StageRegistry,
    };

    let app = create_test_app_context();
    let worker =
        worker_with_model_aliases("http://127.0.0.1:9715", MODEL, &[], WorkerType::Prefill);
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("registered");
    assert!(app.worker_registry.set_worker_overloaded(&worker, true));
    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill_remote": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": {
                            "status": 529,
                            "headers": {
                                "x-busy": "remote",
                                "x-smg-error-code": "spoof",
                                "x-request-id": "spoof",
                                "request-id": "spoof",
                                "traceparent": "00-spoof",
                                "tracestate": "k=v",
                                "access-control-allow-origin": "*"
                            }
                        }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "match": { "model": MODEL }, "profile": "prefill_remote" }]
    }))
    .expect("spec parses");
    let catalog = StageRegistry::builtin().answering_refusal_blocks();
    let applied =
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates without gw judge");
    engine_on(&app.policy_registry, applied);
    let pair = PDRouter::new(&app).await.expect("the pair router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = serde_json::from_value(serde_json::json!({
        "model": MODEL, "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("a token count");
    let response = pair
        .route_messages_count_tokens(None, &tenant, body, MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::from_u16(529).unwrap());
    assert_eq!(response.headers()["x-busy"], "remote");
    assert_eq!(response.headers()["x-smg-error-code"], "no_prefill_servers");
    assert_eq!(
        response
            .headers()
            .get_all("x-smg-error-code")
            .iter()
            .count(),
        1
    );
    for reserved in [
        "x-request-id",
        "request-id",
        "traceparent",
        "tracestate",
        "access-control-allow-origin",
    ] {
        assert!(
            response.headers().get(reserved).is_none(),
            "expected {reserved} to be stripped"
        );
    }
}
