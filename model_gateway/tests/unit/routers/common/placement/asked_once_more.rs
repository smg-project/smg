use std::{cell::Cell, time::Duration};

use smg_grand_central::engine::{DecisionRefused, ADMISSION_LIMIT};

use super::*;
use crate::{
    config::types::{PolicyConfig, RoutingKeyOverrideConfig},
    routers::common::{
        placement::hold::limited_spec,
        prefill_admission::{PrefillAdmission, PrefillAdmissionAttempt},
    },
};

mod charged_once;
mod under_controller;

thread_local! {
    static KEPT: Cell<u32> = const { Cell::new(0) };
}

/// Placement runs on the caller's thread, so taking the count isolates this test's asks.
fn kept() -> u32 {
    KEPT.take()
}

#[derive(Debug)]
struct Keeps {
    place: Option<u32>,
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

const FIRST: &str = "grpc://p:1";

fn under_keeps(first: Stands, place: Option<u32>, lifts: bool) -> (WorkerRegistry, PolicyRegistry) {
    limited_under_keeps(first, place, lifts, None)
}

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
    let policies = engine_registry();
    engine_on(&policies, spec.expect("the stages hold the filter"));
    (registry, policies)
}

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

pub(super) fn shed(reason: ShedReason, emptied_by: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        side: Some(PairSide::Prefill),
    }
}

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

#[test]
fn a_decline_is_asked_once() {
    let registry = pd_registry(&[
        (FIRST, WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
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

/// Placement handles `PrefillsFull` before `pair_came_free`, which must also reject it.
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

#[tokio::test]
async fn a_call_that_asked_twice_writes_its_answer_once() {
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
