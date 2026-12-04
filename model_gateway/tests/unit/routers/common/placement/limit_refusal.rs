//! What the gateway answers a request that a limit of the policy spec in
//! force refused. The engine sheds such a request under the name
//! `admission-limit`, with a retry hint. No engine of this build makes that
//! shed yet, so each case hands a judge the engine's answer as given and
//! reads what the judge makes of it.

use axum::http::StatusCode;
use smg_grand_central::engine::{ADMISSION, ADMISSION_LIMIT};

use super::{
    tests::{one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{config::types::PolicyConfig, routers::common::retry::is_retryable_response};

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
fn hint(answer: &Response) -> Option<&str> {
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

/// The name decides. The same reason under another name is no limit's
/// refusal: it is answered as a shed under that name was before.
#[test]
fn the_same_reason_under_another_name_is_answered_as_before() {
    let held = shed(ShedReason::FlowLimit, ADMISSION, 7);
    assert_eq!(SingleMiss::of(&held), SingleMiss::Shed(ADMISSION));
    let verdict = single(&held);
    assert!(
        matches!(verdict, PlacementFailure::ShedUnder(ADMISSION)),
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
        &registry, &policies, MODEL, &pairs, None, &inputs, &refused, None, None,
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
