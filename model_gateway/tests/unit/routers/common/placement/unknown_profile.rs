use axum::http::StatusCode;

use super::{
    tests::{one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{config::types::PolicyConfig, routers::common::retry::is_retryable_response};

fn shed(reason: ShedReason, name: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: 1,
        side: None,
    }
}

fn declined_name() -> Unplaced {
    shed(ShedReason::PolicyDeclined, PROFILE_OVERRIDE)
}

fn single(unplaced: &Unplaced) -> PlacementFailure {
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let pool = RoutingPool::GrpcPipelineRegular;
    single_failure(&registry, MODEL, pool, None, SingleMiss::of(unplaced))
}

fn holds_the_400(verdict: PlacementFailure) {
    let answer = match verdict {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    };
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    let code = error::extract_error_code_from_response(&answer);
    assert_eq!(code, "unknown_policy_profile");
    assert_eq!(code, UNKNOWN_PROFILE_CODE);
    assert!(answer.headers().get(RETRY_AFTER).is_none(), "no hint");
    assert!(!is_retryable_response(&answer), "it ends the retries");
    assert!(Refusal::of(&answer).is_none(), "no refusal line");
}

#[test]
fn a_single_request_that_names_no_profile_of_its_binding_is_answered_400() {
    let declined = declined_name();
    assert_eq!(
        SingleMiss::of(&declined),
        SingleMiss::unnamed(Unnamed::Profile)
    );
    holds_the_400(single(&declined));
}

#[test]
fn a_pool_nobody_is_in_keeps_its_answer_under_a_declined_name() {
    let nobody = WorkerRegistry::new();
    let pool = RoutingPool::GrpcPipelineRegular;
    let miss = SingleMiss::of(&declined_name());
    let verdict = single_failure(&nobody, MODEL, pool, None, miss);
    assert!(
        matches!(verdict, PlacementFailure::NoCandidates),
        "{verdict:?}"
    );
}

#[test]
fn a_shed_under_the_name_that_is_no_decline_is_answered_as_before() {
    let other = shed(ShedReason::NoEndpoints, PROFILE_OVERRIDE);
    assert_eq!(SingleMiss::of(&other), SingleMiss::Shed(PROFILE_OVERRIDE));
    let verdict = single(&other);
    assert!(
        matches!(verdict, PlacementFailure::ShedUnder(PROFILE_OVERRIDE)),
        "{verdict:?}"
    );
}

#[test]
fn a_pair_that_names_no_profile_of_its_binding_is_answered_400_for_no_side() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let declined = declined_name();
    let PairFailure { role, verdict } = *pair_unplaced(
        &registry, &policies, MODEL, &pairs, None, &inputs, &declined, None, None, None,
    );
    assert_eq!(role, WorkerRole::Single);
    holds_the_400(verdict);
}
