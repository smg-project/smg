//! What the gateway answers a request that a limit of the policy spec in
//! force refused. The engine sheds such a request under the name
//! `admission-limit`, with a retry hint. Each case of an answer hands a
//! judge the engine's answer as given and reads what the judge makes of
//! it. The last case runs an engine under a limit, and reads what a pair
//! that waits for a prefill's slot is charged.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::StatusCode;
use smg_grand_central::{
    document::{Admission, AppliedSpec, BindingAdmission, PolicySpec},
    engine::ADMISSION_LIMIT,
};

use super::{
    tests::{engine_on, one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        prefill_admission::{acquire_prefill, PrefillAdmission},
        retry::is_retryable_response,
    },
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

/// What the one limit of the admission `batch` counted under the engine
/// of `policies`, as the engine's page of series says it: the requests
/// it passed, and those over it.
fn counted(policies: &PolicyRegistry) -> [u64; 2] {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    ["passed", "would-refuse"].map(|result| {
        let row = format!(
            r#"smg_policy_admission_limit_requests_total{{admission="batch",limit="0",result="{result}"}} "#
        );
        let count = page.lines().find_map(|line| line.strip_prefix(&row));
        count.expect("the limit's row").parse().expect("a count")
    })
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
    let mut ran = false;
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
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let limits = serde_json::json!({
        "enabled": true,
        "limits": [{ "by": "admission", "requests_per_minute": 2 }],
    });
    let limits: Admission = serde_json::from_value(limits).expect("an admission");
    document.admissions.insert("batch".to_owned(), limits);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    engine_on(
        &policies,
        AppliedSpec::validate(&document).expect("a valid document"),
    );
    let pairs = pairs_of(&registry, &policies);
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let hand_on = |pair: PlacedPair| {
        let (prefill, unsent) = pair.prefill.unsent();
        ((prefill, pair.decode), unsent)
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
