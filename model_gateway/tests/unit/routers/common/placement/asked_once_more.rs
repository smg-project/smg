//! A pair asked of the gateway's own engine once more. The engine reads a
//! pair's workers, and the gateway reads them again behind a miss. Where
//! the engine shed the pair for want of a worker and that later read finds
//! a worker available on each side, the gateway asks the engine once more,
//! as its classic placement makes one pass more, and that answer is the
//! call's. Nothing else is asked again, and no pair is asked a third time.
//!
//! Each case stands two prefills and one decode. All but the decline's run
//! the stock pair document with a filter of the case's own among the
//! prefill profile's ([`Keeps`]). The filter makes the turn inside the
//! call, with no sleep and no thread, and counts its calls on the case's
//! thread: twice the calls of one ask say that the engine was asked twice
//! ([`kept`]). The engine counts the shed that answers a call, once: where
//! a second ask follows, the first ask's count is taken back.
//!
//! A pair that its second ask places under a rate limit is charged once:
//! that case stands in a file of its own ([`charged_once`]). So does the
//! case of a gateway under a controller's address, whose controller did not
//! answer the pair ([`under_controller`]).

use std::{cell::Cell, time::Duration};

use smg_grand_central::engine::{DecisionRefused, ADMISSION_LIMIT};

use super::*;
use crate::routers::common::{
    placement::hold::limited_spec,
    prefill_admission::{PrefillAdmission, PrefillAdmissionAttempt},
};

mod charged_once;
mod under_controller;

thread_local! {
    /// The calls of [`Keeps`] on this thread since the last read ([`kept`]).
    static KEPT: Cell<u32> = const { Cell::new(0) };
}

/// The calls of [`Keeps`] on this thread since the last read, which this
/// read clears. A placing call runs on its caller's thread, so a case
/// counts its own asks alone.
fn kept() -> u32 {
    KEPT.take()
}

/// A filter of a host's own for the prefill profile. It keeps the worker
/// at one place of its list, or nobody. Where the case hands it a worker,
/// each of its calls makes that worker ready: a veto that lifts inside one
/// call, behind the engine's read of its workers.
#[derive(Debug)]
struct Keeps {
    /// The place of the list that it keeps: `None` keeps nobody.
    place: Option<u32>,
    /// The worker that its calls make ready.
    lifts: Option<Arc<dyn Worker>>,
}

impl Filter for Keeps {
    fn name(&self) -> &'static str {
        "keeps"
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        KEPT.set(KEPT.get() + 1);
        if let Some(worker) = &self.lifts {
            worker.set_status(WorkerStatus::Ready);
        }
        self.place == Some(candidate.position)
    }
}

/// The first prefill of the cases' fleet.
const FIRST: &str = "grpc://p:1";

/// Two prefills and one decode on one KV transport, the first prefill
/// left as `first`, and the policies of a gateway whose engine runs the
/// stock pair document with [`Keeps`] among the prefill profile's filters.
/// The filter keeps the worker at `place`, and makes the first prefill
/// ready at each call where `lifts`.
fn under_keeps(first: Stands, place: Option<u32>, lifts: bool) -> (WorkerRegistry, PolicyRegistry) {
    limited_under_keeps(first, place, lifts, None)
}

/// [`under_keeps`] with the pair's binding under an admission of the rate
/// limits `limits`, where the case states some ([`limited_spec`]).
fn limited_under_keeps(
    first: Stands,
    place: Option<u32>,
    lifts: bool,
    limits: Option<serde_json::Value>,
) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[
        (FIRST, WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    leave(&registry, FIRST, first);
    let lifts = lifts.then(|| registry.get_by_url(FIRST).expect("registered"));
    let mut stages = StageRegistry::builtin();
    let made = stages.filter("keeps", move || {
        Box::new(Keeps {
            place,
            lifts: lifts.clone(),
        })
    });
    made.expect("a free name");
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let prefill = document.profiles.get_mut("prefill");
    let prefill = prefill.expect("the prefill's profile");
    prefill.filter.push("keeps".into());
    if let Some(limits) = limits {
        document = limited_spec(document, limits);
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(&policies, spec.expect("the stages hold the filter"));
    (registry, policies)
}

/// One pair asked of the gateway's placement over `registry`, with what
/// `inputs` state and the prefills' admission limit where the case has one.
fn ask(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    inputs: PlacementInputs<'_>,
    limit: Option<&PrefillSelectionContext<'_>>,
) -> Result<PlacedPair, Box<PairFailure>> {
    let pairs = pairs_of(registry, policies);
    let stated = Stated::nothing;
    select_pair(
        registry, policies, MODEL, &pairs, None, limit, inputs, stated, None,
    )
}

/// The sheds that the engine's page of series counts, over every reason
/// and name: one for each call of the gateway that a shed answered.
pub(super) fn sheds(policies: &PolicyRegistry) -> u64 {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let rows = page.lines().filter_map(|line| {
        let row = line.strip_prefix("smg_policy_sheds_total{")?;
        let count = row.rsplit(' ').next()?;
        Some(count.parse::<u64>().expect("a count"))
    });
    rows.sum()
}

/// A prefill whose veto lifts inside the call is placed. The first
/// prefill is not ready, and the filter keeps it alone: the engine reads
/// it as vetoed and sheds the pair, since the filter keeps nobody else.
/// The filter's call made it ready, so the gateway's read behind the miss
/// finds a prefill and a decode available. The engine is asked once more,
/// and the pair stands on the first prefill. The engine counts no shed:
/// the first ask's is taken back, and the call's answer is a placement.
#[test]
fn a_prefill_whose_veto_lifts_inside_the_call_is_placed() {
    let (registry, policies) = under_keeps(Stands::Down, Some(0), true);
    let placed = ask(&registry, &policies, PlacementInputs::default(), None);
    let pair = match placed {
        Ok(pair) => pair,
        Err(failure) => panic!("{:?} for {:?}", failure.verdict, failure.role),
    };
    assert_eq!(pair.prefill.url(), FIRST);
    assert_eq!(sheds(&policies), 0, "a placed call counts no shed");
}

/// Where that prefill is at its admission limit, the pair waits for its
/// room, as a classic placement's second pass says the wait. The engine's
/// second answer is that every prefill is at the limit: the route waits
/// for a slot and asks again. The engine counts no shed: the first ask's
/// is taken back, and a wait counts none.
#[test]
fn a_prefill_whose_veto_lifts_at_its_limit_makes_the_pair_wait() {
    let (registry, policies) = under_keeps(Stands::Down, Some(0), true);
    let first = registry.get_by_url(FIRST).expect("registered");
    first.increment_load();
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    let mut failure = None;
    let inputs = PlacementInputs::default();
    let waited = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
        failure = ask(&registry, &policies, inputs, Some(limit)).err();
        PrefillAdmissionAttempt::<()>::Unavailable
    });
    assert!(runtime.block_on(waited).is_err());
    let failure = failure.expect("no prefill has room");
    let read = (failure.role, failure.is_at_capacity());
    assert_eq!(read, (WorkerRole::Prefill, true), "{:?}", failure.verdict);
    assert_eq!(sheds(&policies), 0, "a wait counts no shed");
}

/// A pair is asked once more at the most. Both prefills are ready, and the
/// filter keeps nobody: the engine sheds the pair at each ask, and the
/// gateway's read finds both sides available each time. The engine is
/// asked twice and no more: the filter is called twice as often as by one
/// ask, which an ask made again at its attempt is. The answer is the one a
/// single ask gave: the prefill's role, under the filter's name. The engine
/// counts one shed for the call that both asks refused.
#[test]
fn a_pair_is_asked_once_more_and_no_third_time() {
    let (registry, policies) = under_keeps(Stands::Open, None, false);
    let again = PlacementInputs {
        asked_again: true,
        ..PlacementInputs::default()
    };
    assert!(ask(&registry, &policies, again, None).is_err());
    let (one, before) = (kept(), sheds(&policies));
    assert!(one > 0, "an ask calls the filter");
    let placed = ask(&registry, &policies, PlacementInputs::default(), None);
    let failure = placed.err().expect("the filter keeps nobody");
    let under = matches!(failure.verdict, PlacementFailure::ShedUnder("keeps"));
    assert!(under, "{:?}", failure.verdict);
    assert_eq!(failure.role, WorkerRole::Prefill);
    assert_eq!(kept(), 2 * one, "two asks, and no third");
    assert_eq!(sheds(&policies), before + 1, "one refused call, one shed");
}

/// A shed of the engine's for `reason` under `emptied_by`, as the gateway's
/// read behind a miss is handed one. It names the prefill side, which that
/// read does not look at.
pub(super) fn shed(reason: ShedReason, emptied_by: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        side: Some(PairSide::Prefill),
    }
}

/// A side with nobody available at the gateway's read is asked once. No
/// prefill is ready, so the engine sheds the pair and the gateway's read
/// closes the prefill side: the answer is that side's, and nothing is
/// asked again. That read, the one road to a second ask, says no to a
/// shed for want of a worker over these lists.
#[test]
fn a_side_closed_at_the_gateways_read_is_asked_once() {
    let (registry, policies) = under_keeps(Stands::Down, Some(0), false);
    leave(&registry, "grpc://p:2", Stands::Down);
    let inputs = PlacementInputs::default();
    let placed = ask(&registry, &policies, inputs, None);
    let failure = placed.err().expect("no prefill is ready");
    let read = (failure.role, kind(&failure.verdict));
    assert_eq!(read, (WorkerRole::Prefill, "unavailable"));
    let pairs = pairs_of(&registry, &policies);
    let for_want = shed(ShedReason::NoEndpoints, "keeps");
    assert!(!pair_came_free(&pairs, None, &inputs, &for_want));
    assert_eq!(sheds(&policies), 1, "one refused call, one shed");
}

/// A route's rule that takes no worker is asked once. Every worker is
/// ready, and the request's own rule refuses each: the gateway's read
/// finds nobody that the request may use, so nothing is asked again. That
/// read says no to a shed for want of a worker under this rule.
#[test]
fn a_rule_that_takes_no_worker_is_asked_once() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let nobody = |_: &dyn Worker| false;
    let inputs = PlacementInputs {
        candidate_filter: Some(&nobody),
        ..PlacementInputs::default()
    };
    let placed = ask(&registry, &policies, inputs, None);
    let failure = placed.err().expect("the rule takes nobody");
    assert_eq!(failure.role, WorkerRole::Prefill, "{:?}", failure.verdict);
    let pairs = pairs_of(&registry, &policies);
    let for_want = shed(ShedReason::NoEndpoints, "keeps");
    assert!(!pair_came_free(&pairs, None, &inputs, &for_want));
    assert_eq!(sheds(&policies), 1, "one refused call, one shed");
}

/// A decline is asked once. The fleet stands ready under the stock pair of
/// two hash rings, and the request names a worker by a number that reaches
/// no prefill: the engine declines it under the name of that word. Both
/// sides read available, and nothing is asked again: no worker's state
/// made this answer.
#[test]
fn a_decline_is_asked_once() {
    let registry = pd_registry(&[
        (FIRST, WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let document = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing");
    let spec = AppliedSpec::validate(&document.expect("the pair presets"));
    engine_on(&policies, spec.expect("a valid document"));
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-target-worker", "2".parse().expect("a value"));
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..PlacementInputs::default()
    };
    let placed = ask(&registry, &policies, inputs, None);
    let failure = placed.err().expect("the number reaches no prefill");
    let verdict = &failure.verdict;
    let declined = matches!(verdict, PlacementFailure::PolicyDeclined(TARGET_WORKER));
    assert!(declined, "{verdict:?}");
    assert_eq!(sheds(&policies), 1, "one refused call, one shed");
}

/// The second ask follows one answer alone: a first ask's shed for want of
/// a worker that is no decline and no refusal of a limit. With a worker
/// available on each side, every other answer of the engine is asked once:
/// a shed as saturated, at a limit, by a policy's decline or past its time,
/// a shed under the worker the request names or under a limit's name, the
/// engine's own refusal, and each wait. The wait for a prefill's room is
/// answered ahead of this test, and is refused here all the same.
#[test]
fn a_shed_for_want_of_a_worker_alone_is_asked_once_more() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let pairs = pairs_of(&registry, &policies);
    let first = PlacementInputs::default();
    let again = PlacementInputs {
        asked_again: true,
        ..first
    };
    let for_want = shed(ShedReason::NoEndpoints, "keeps");
    assert!(pair_came_free(&pairs, None, &first, &for_want));
    assert!(!pair_came_free(&pairs, None, &again, &for_want));
    let once = [
        shed(ShedReason::Saturated, "keeps"),
        shed(ShedReason::FlowLimit, "keeps"),
        shed(ShedReason::PolicyDeclined, "keeps"),
        shed(ShedReason::Deadline, "keeps"),
        shed(ShedReason::NoEndpoints, TARGET_WORKER),
        shed(ShedReason::NoEndpoints, ADMISSION_LIMIT),
        Unplaced::Refused(DecisionRefused::PairSide),
        Unplaced::Queued,
        Unplaced::PrefillsFull,
        Unplaced::NoWorkers,
    ];
    for unplaced in once {
        let asked = pair_came_free(&pairs, None, &first, &unplaced);
        assert!(!asked, "{unplaced:?}");
    }
}

/// A call that asked twice writes its answer once. For the pair that the
/// second ask placed, the gateway counts one selection a side, and a traced
/// request's record holds that pair's two rows: nothing of the first ask's
/// shed, which the engine counts no more. A traced pair that both asks shed
/// records one row with no worker, as a pair asked once does, and the
/// engine counts one shed for it.
#[tokio::test]
async fn a_call_that_asked_twice_writes_its_answer_once() {
    // The worker of each row of the record in scope, empty where a row
    // names none.
    let recorded = || {
        let rows = cache_trace::captured_selections();
        let worker = |row: &serde_json::Value| row["worker"].as_str().unwrap_or("").to_owned();
        rows.iter().map(worker).collect::<Vec<_>>()
    };
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let (registry, policies) = under_keeps(Stands::Down, Some(0), true);
    let rows = cache_trace::scope(true, async {
        let asked = || ask(&registry, &policies, PlacementInputs::default(), None);
        assert!(metrics::with_local_recorder(&recorder, asked).is_ok());
        recorded()
    })
    .await;
    assert_eq!(rows, [FIRST, "grpc://d:1"], "the placed pair's rows");
    let page = recorder.handle().render();
    let selections = page.lines().filter_map(|line| {
        let row = line.strip_prefix("smg_worker_selection_total{")?;
        row.rsplit(' ').next()?.parse::<u64>().ok()
    });
    assert_eq!(selections.sum::<u64>(), 2, "a selection a side");
    assert_eq!(sheds(&policies), 0, "a placed call counts no shed");

    let (registry, policies) = under_keeps(Stands::Open, None, false);
    let rows = cache_trace::scope(true, async {
        let placed = ask(&registry, &policies, PlacementInputs::default(), None);
        assert!(placed.is_err());
        recorded()
    })
    .await;
    assert_eq!(rows, [""], "one row, with no worker");
    assert_eq!(sheds(&policies), 1, "one refused call, one shed");
}
