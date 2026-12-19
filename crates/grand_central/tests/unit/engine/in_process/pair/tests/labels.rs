//! Binding labels restrict each side within the host's places before either profile runs,
//! including canary profiles. A later decode must also match its binding's labels.
//! If labels empty either side, that side is named before any demand failure. Prefill wins
//! if labels empty both. Decode numbers require host places. Labels alone preserve numbering,
//! but with places supplied, demand failures take precedence and numbering skips rejected decodes.

use serde_json::json;
use smg_worker::load::state::one_rank_load_reqs_only;

use super::*;
use crate::{
    document::spec::{BindingSpec, Bounds, ProfileNames},
    engine::in_process::{made::Made, request::PlaceRequest},
};

/// No standing veto of the host on either list.
const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

/// A model of the binding that lists no label.
const PLAIN: &str = "plain-1";

const NONE_CARRIES: (ShedReason, &str) = (ShedReason::NoEndpoints, "binding-labels");

fn applied(mut document: PolicySpec) -> AppliedSpec {
    document.generation = 3;
    document.view.labels = vec!["tier=gold".into()];
    let catalog = StageRegistry::builtin().holding_labels();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document")
}

/// Only `MODEL` requires `tier=gold`.
fn gold(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    let rest = document.bindings[0].clone();
    let mut held = rest.clone();
    held.matcher.model = MODEL.into();
    held.labels = vec!["tier=gold".into()];
    document.bindings = vec![held, rest];
    applied(document)
}

fn side(name: &str, worker_type: WorkerType, carries: &[bool]) -> Arc<[Arc<dyn Worker>]> {
    let made = |(at, &gold): (usize, &bool)| {
        let spec = WorkerSpec {
            worker_type,
            ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
        };
        let made = <BasicWorkerBuilder>::from_spec(spec).health_config(no_health_check());
        let made = if gold {
            made.label("tier", "gold")
        } else {
            made
        };
        let worker = made.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker) as Arc<dyn Worker>
    };
    carries.iter().enumerate().map(made).collect()
}

fn carrying(spec: AppliedSpec, carries: [&[bool]; 2]) -> Host {
    let prefills = side("prefill", WorkerType::Prefill, carries[0]);
    let decodes = side("decode", WorkerType::Decode, carries[1]);
    Host::over((spec, Arc::default()), prefills, decodes)
}

/// `sees` receives the side (0 for prefill, 1 for decode) and the position within it.
fn seeing(carries: [&[bool]; 2], sees: impl Fn(usize, usize) -> bool) -> Host {
    let mut host = carrying(gold("round_robin", "round_robin"), carries);
    let said = |side: usize, list: &Arc<[Arc<dyn Worker>]>| {
        let mut places = 0..;
        let facts = list
            .iter()
            .map(|_| FixedFacts {
                vision: sees(side, places.next().expect("a place")),
                ..FixedFacts::default()
            })
            .collect();
        PublishedList::stating_with_summary(
            Arc::clone(list),
            facts,
            smg_worker::runtime::PoolRoutingSummary::from_workers(list),
        )
    };
    host.lists = [said(0, &host.prefills), said(1, &host.decodes)];
    host
}

fn asked(
    host: &Host,
    (model, seed): (&'static str, u64),
    constraints: Constraints<'_>,
    places: [Option<&[u32]>; 2],
) -> Decision {
    let stated = RequestFacts {
        model,
        seed,
        ..facts()
    };
    host.decide_stated(&OPEN, (stated, None), constraints, places, UNMASKED)
}

fn shed_on(decision: &Decision) -> ((ShedReason, &'static str), Option<PairSide>) {
    (shed_of(decision), side_of(decision))
}

fn taken(
    host: &Host,
    model: &'static str,
    constraints: Constraints<'_>,
    places: [Option<&[u32]>; 2],
) -> [BTreeSet<usize>; 2] {
    let mut sides = [BTreeSet::new(), BTreeSet::new()];
    for seed in 0..32 {
        let decision = asked(host, (model, seed), constraints, places);
        let (prefill, decode) = host.picked(&decision);
        sides[0].insert(prefill);
        sides[1].insert(decode);
    }
    sides
}

fn pixels() -> Constraints<'static> {
    demanding(Demands {
        vision: true,
        ..Demands::default()
    })
}

#[test]
fn a_labelled_pair_is_decided_among_the_workers_of_each_side_that_carry_its_labels() {
    let carries: [&[bool]; 2] = [&[true, false, true, false], &[false, true, false, true]];
    let host = carrying(gold("round_robin", "round_robin"), carries);
    let free = Constraints::default();
    let held = taken(&host, MODEL, free, [None, None]);
    assert_eq!(held, [BTreeSet::from([0, 2]), BTreeSet::from([1, 3])]);
    let all = BTreeSet::from([0, 1, 2, 3]);
    assert_eq!(taken(&host, PLAIN, free, [None, None]), [all.clone(), all]);
    let first = prefill_alone(worker_id(host.prefills[0].as_ref()));
    let again = |seed| host.picked(&host.decide_held(&OPEN, seed, Some(&first)));
    let decodes: BTreeSet<usize> = (0..32).map(|seed| again(seed).1).collect();
    assert_eq!(decodes, BTreeSet::from([1, 3]));
}

/// Both bindings require the same label, so the trace identifies which prefill profile ran.
#[test]
fn a_pair_whose_binding_its_prompts_size_chooses_is_held_to_its_bindings_labels() {
    const LONG: u32 = 4_096;
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let long = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    let mut rest = document.bindings[0].clone();
    rest.labels = vec!["tier=gold".into()];
    let mut first = rest.clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(LONG),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut first.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    document.bindings = vec![first, rest];
    let carries: [&[bool]; 2] = [&[false, true, false, true], &[true, false, true, false]];
    let host = carrying(applied(document), carries);
    // Profile IDs follow name order (`decode`, `long`, `prefill`).
    for (tokens, profile) in [(LONG, 1), (LONG - 1, 2)] {
        let mut sides = [BTreeSet::new(), BTreeSet::new()];
        for seed in 0..32 {
            let stated = RequestFacts {
                seed,
                prompt_tokens: tokens,
                ..facts()
            };
            let free = Constraints::default();
            let decision = host.decide_stated(&OPEN, (stated, None), free, [None; 2], UNMASKED);
            let ran = decision.pick().expect("a pick").trace.profile;
            assert_eq!(ran, profile, "{tokens} token ids");
            let (prefill, decode) = host.picked(&decision);
            sides[0].insert(prefill);
            sides[1].insert(decode);
        }
        let held = [BTreeSet::from([1, 3]), BTreeSet::from([0, 2])];
        assert_eq!(sides, held, "{tokens} token ids");
    }
    let first = prefill_alone(worker_id(host.prefills[1].as_ref()));
    let again = |seed| host.picked(&host.decide_held(&OPEN, seed, Some(&first)));
    let decodes: BTreeSet<usize> = (0..32).map(|seed| again(seed).1).collect();
    assert_eq!(decodes, BTreeSet::from([0, 2]));
}

#[test]
fn a_labelled_pairs_places_and_demand_are_judged_among_the_workers_that_carry_its_labels() {
    // Decode 0 lacks vision and decode 2 lacks the label.
    let carries: [&[bool]; 2] = [&[true, true], &[true, true, false, true]];
    let host = seeing(carries, |side, at| side == 0 || at != 0);
    let free = Constraints::default();
    type Places = Option<&'static [u32]>;
    let decodes = |model, cx: Constraints<'static>, places: Places| {
        taken(&host, model, cx, [None, places])[1].clone()
    };
    assert_eq!(decodes(MODEL, free, None), BTreeSet::from([0, 1, 3]));
    assert_eq!(decodes(MODEL, free, Some(&[1, 2])), BTreeSet::from([1]));
    assert_eq!(decodes(MODEL, pixels(), None), BTreeSet::from([1, 3]));
    assert_eq!(decodes(MODEL, pixels(), Some(&[0, 1])), BTreeSet::from([1]));
    assert_eq!(decodes(PLAIN, pixels(), None), BTreeSet::from([1, 2, 3]));
    let blind = asked(&host, (MODEL, 0), pixels(), [None, Some(&[0])]);
    let unseen = (ShedReason::NoEndpoints, "vision");
    assert_eq!(shed_on(&blind), (unseen, Some(PairSide::Decode)));
}

#[test]
fn a_side_the_labels_leave_nobody_sheds_the_pair_under_the_labels_name() {
    let shed_over = |carries: [&[bool]; 2], places: [Option<&[u32]>; 2]| {
        let host = carrying(gold("round_robin", "round_robin"), carries);
        shed_on(&asked(&host, (MODEL, 0), Constraints::default(), places))
    };
    let (prefills, decodes) = (Some(PairSide::Prefill), Some(PairSide::Decode));
    let whole = [None, None];
    let none: [&[bool]; 2] = [&[false, false], &[true, true]];
    assert_eq!(shed_over(none, whole), (NONE_CARRIES, prefills));
    let none: [&[bool]; 2] = [&[true, true], &[false, false]];
    assert_eq!(shed_over(none, whole), (NONE_CARRIES, decodes));
    assert_eq!(
        shed_over([&[false], &[false]], whole),
        (NONE_CARRIES, prefills)
    );
    let outside: [&[bool]; 2] = [&[true, true], &[true, false]];
    let held = [None, Some(&[1][..])];
    assert_eq!(shed_over(outside, held), (NONE_CARRIES, decodes));
}

#[test]
fn the_labels_shed_goes_ahead_of_a_demands_across_a_pairs_sides() {
    let carries: [&[bool]; 2] = [&[true, true], &[false, false]];
    let host = seeing(carries, |side, _| side == 1);
    let held = asked(&host, (MODEL, 0), pixels(), [None, None]);
    assert_eq!(shed_on(&held), (NONE_CARRIES, Some(PairSide::Decode)));
    let plain = asked(&host, (PLAIN, 0), pixels(), [None, None]);
    let unseen = (ShedReason::NoEndpoints, "vision");
    assert_eq!(shed_on(&plain), (unseen, Some(PairSide::Prefill)));
}

#[test]
fn a_labelled_pairs_number_goes_ahead_of_no_demands_shed_of_its_prefills() {
    let host = seeing([&[true, true], &[true, true]], |side, _| side == 1);
    let numbered = Constraints {
        target_worker: Some(1),
        ..pixels()
    };
    let lent = [None, Some(&[0, 1][..])];
    let unseen = ((ShedReason::NoEndpoints, "vision"), Some(PairSide::Prefill));
    for model in [MODEL, PLAIN] {
        let decision = asked(&host, (model, 0), numbered, lent);
        assert_eq!(shed_on(&decision), unseen, "{model}");
    }
}

/// Subset hints, request places, empty lists and explicit empty host places can fail before labels.
#[test]
fn what_stands_ahead_of_the_labels_shed_reads_as_under_any_binding() {
    let both = |host: &Host, cx: Constraints<'_>, places: [Option<&[u32]>; 2]| {
        [MODEL, PLAIN].map(|model| shed_on(&asked(host, (model, 0), cx, places)))
    };
    let free = Constraints::default();
    let bare = carrying(
        gold("round_robin", "round_robin"),
        [&[false; 2], &[false; 2]],
    );
    let hinted = Constraints {
        subset_hint: Some(1),
        ..free
    };
    let [held, plain] = both(&bare, hinted, [None, None]);
    let declined = (ShedReason::PolicyDeclined, SUBSET_HINT);
    assert_eq!((held, plain.0), (plain, declined));
    let own = Constraints {
        places: Some(&[0]),
        ..free
    };
    let [held, plain] = both(&bare, own, [None, None]);
    let declined = (ShedReason::PolicyDeclined, single::PLACES);
    assert_eq!((held, plain.0), (plain, declined));
    for carries in [true, false] {
        let alone = carrying(gold("round_robin", "round_robin"), [&[carries], &[]]);
        let [held, plain] = both(&alone, free, [None, None]);
        assert_eq!(held, plain, "the prefill carries the label: {carries}");
        assert_ne!(held.0, NONE_CARRIES);
    }
    let unheld = carrying(gold("round_robin", "round_robin"), [&[true], &[false]]);
    let [held, plain] = both(&unheld, free, [None, Some(&[])]);
    assert_eq!(held, plain);
    assert_ne!(held.0, NONE_CARRIES);
    // An omitted list of places leaves the whole side available for label checks.
    let whole = asked(&unheld, (MODEL, 0), free, [None, None]);
    assert_eq!(shed_on(&whole), (NONE_CARRIES, Some(PairSide::Decode)));
}

/// Here `target-worker` rejects numbers past the host's places or pointing to unlabelled decodes.
#[test]
fn a_labelled_pairs_number_counts_the_decodes_its_labels_leave_out() {
    let numbered = |number: u32| Constraints {
        target_worker: Some(number),
        ..Constraints::default()
    };
    let under_target = (ShedReason::NoEndpoints, "target-worker");
    let missed = (under_target, Some(PairSide::Decode));
    let carries: [&[bool]; 2] = [&[false, true], &[false, true, true, false]];
    let host = carrying(gold("round_robin", "round_robin"), carries);
    let held = prefill_alone(worker_id(host.prefills[1].as_ref()));
    for lent in [&[0, 1, 2, 3][..], &[1, 3][..]] {
        let places = [None, Some(lent)];
        let reaches = lent.iter().map(|&at| Some(at as usize)).chain([None]);
        for (number, reached) in (0..).zip(reaches) {
            let first = asked(&host, (MODEL, 0), numbered(number), places);
            let again = host.decide_among(&OPEN, 0, Some(&held), numbered(number), places);
            match reached {
                Some(decode @ (1 | 2)) => {
                    assert_eq!(host.picked(&first), (1, decode), "{number} of {lent:?}");
                    assert_eq!(host.picked(&again).1, decode, "{number} of {lent:?}, again");
                }
                _ => {
                    assert_eq!(shed_on(&first), missed, "{number} of {lent:?}");
                    assert_eq!(shed_on(&again), missed, "{number} of {lent:?}, again");
                }
            }
            if let Some(decode) = reached {
                let plain = asked(&host, (PLAIN, 0), numbered(number), places);
                assert_eq!(host.picked(&plain).1, decode, "{number} of {lent:?}, plain");
            }
        }
    }
}

/// The host's places must follow the decode buffers into the single plan for the sessions rule.
#[test]
fn a_labelled_pairs_number_counts_its_decodes_where_its_rule_places_the_decode_side() {
    use crate::document::spec::Assignment;

    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pair.expect("the pair presets");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
    rule.sides = Some(vec!["decode".to_owned()]);
    let rest = document.bindings[0].clone();
    let mut ruled = rest.clone();
    ruled.matcher.model = MODEL.into();
    ruled.labels = vec!["tier=gold".into()];
    document.bindings = vec![ruled, rest];
    document.set_rule(0, Some(rule));
    let carries: [&[bool]; 2] = [&[false, true], &[false, true, true, false]];
    let host = carrying(applied(document), carries);
    let held = prefill_alone(worker_id(host.prefills[1].as_ref()));
    let missed = (
        (ShedReason::NoEndpoints, "target-worker"),
        Some(PairSide::Decode),
    );
    let places = [None, Some(&[0, 1, 2, 3][..])];
    for number in 0..4_u32 {
        let numbered = Constraints {
            target_worker: Some(number),
            ..Constraints::default()
        };
        // A key of its own a number: no other number's pin stands for it.
        let stated = RequestFacts {
            session_key: Identity {
                hash: 77 + u64::from(number),
                plain: None,
            },
            ..facts()
        };
        let first = host.decide_stated(&OPEN, (stated, None), numbered, places, UNMASKED);
        let again = host.decide_stated(&OPEN, (stated, Some(&held)), numbered, places, UNMASKED);
        match number {
            1 | 2 => {
                let decode = number as usize;
                assert_eq!(host.picked(&first), (1, decode), "{number}");
                assert_eq!(host.picked(&again).1, decode, "{number}, again");
                // The rule's run placed the side: its verdict rides the pair.
                for decision in [&first, &again] {
                    let pick = decision.pick().expect("a pick");
                    let pair = pick.targets.first().and_then(|first| first.pair);
                    let verdict = pair.expect("a pair").decode_verdict;
                    assert_ne!(verdict, DecodeVerdict::NONE, "{number}");
                }
            }
            _ => {
                assert_eq!(shed_on(&first), missed, "{number}");
                assert_eq!(shed_on(&again), missed, "{number}, again");
            }
        }
    }
}

/// A label failure takes precedence over a number when the host supplies decode places.
#[test]
fn a_labelled_pairs_number_is_counted_behind_its_labels_shed_and_beside_places_alone() {
    let numbered = Constraints {
        target_worker: Some(0),
        ..Constraints::default()
    };
    let lent = [None, Some(&[0, 1][..])];
    let lists: [[&[bool]; 2]; 2] = [[&[true; 2], &[false; 2]], [&[false; 2], &[true; 2]]];
    for (carries, side) in lists.into_iter().zip([PairSide::Decode, PairSide::Prefill]) {
        let host = carrying(gold("round_robin", "round_robin"), carries);
        let decision = asked(&host, (MODEL, 0), numbered, lent);
        let left = (NONE_CARRIES, Some(side));
        assert_eq!(shed_on(&decision), left, "{carries:?}");
    }
    let host = carrying(gold("round_robin", "round_robin"), [&[true; 2], &[true; 2]]);
    let declined = (ShedReason::PolicyDeclined, "target-worker");
    for model in [MODEL, PLAIN] {
        let decision = asked(&host, (model, 0), numbered, [None, None]);
        assert_eq!(shed_on(&decision), (declined, None), "{model}");
    }
}

/// On both calls, places produced by demand filtering cannot supply missing host places.
#[test]
fn a_labelled_pairs_number_beside_no_places_is_declined_ahead_of_its_demand() {
    let numbered = Constraints {
        target_worker: Some(0),
        ..pixels()
    };
    let declined = ((ShedReason::PolicyDeclined, "target-worker"), None);
    let whole = [None, None];
    let blind = seeing([&[true, true], &[true, true]], |side, _| side == 1);
    // Both prefills see images, but only the unlabelled decode does.
    let carries: [&[bool]; 2] = [&[true, true], &[true, false]];
    let one_sees = seeing(carries, |side, at| side == 0 || at == 1);
    for (host, fleet) in [(&blind, "blind prefills"), (&one_sees, "one decode sees")] {
        let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
        for model in [MODEL, PLAIN] {
            let first = asked(host, (model, 0), numbered, whole);
            assert_eq!(shed_on(&first), declined, "{fleet}, {model}");
            let stated = RequestFacts { model, ..facts() };
            let sides = (stated, Some(&held));
            let again = host.decide_stated(&OPEN, sides, numbered, whole, UNMASKED);
            assert_eq!(shed_on(&again), declined, "{fleet}, {model}, again");
        }
    }
}

/// With places supplied, a demand that rules out every remaining decode fails at its own stage.
#[test]
fn a_labelled_pairs_number_passes_over_a_decode_its_demand_refuses() {
    let numbered = |number: u32| Constraints {
        target_worker: Some(number),
        ..pixels()
    };
    let lent = [None, Some(&[0, 1][..])];
    let under_target = (ShedReason::NoEndpoints, "target-worker");
    let missed = (under_target, Some(PairSide::Decode));
    let sees = |side: usize, at: usize| side == 0 || at == 1;
    let host = seeing([&[true, true], &[true, true]], sees);
    for model in [MODEL, PLAIN] {
        let reached = asked(&host, (model, 0), numbered(0), lent);
        assert_eq!(host.picked(&reached).1, 1, "{model}");
        let past = asked(&host, (model, 0), numbered(1), lent);
        assert_eq!(shed_on(&past), missed, "{model}");
    }
    let host = seeing([&[true, true], &[true, false]], sees);
    let unseen = ((ShedReason::NoEndpoints, "vision"), Some(PairSide::Decode));
    for number in [0, 1] {
        let held = asked(&host, (MODEL, 0), numbered(number), lent);
        assert_eq!(shed_on(&held), unseen, "{number}");
    }
    let plain = asked(&host, (PLAIN, 0), numbered(0), lent);
    assert_eq!(host.picked(&plain).1, 1);
}

/// With all prefills overloaded, the default ignores the number but still respects labels.
#[test]
fn a_labelled_pairs_default_under_a_number_hands_no_decode_its_labels_leave_out() {
    let carries: [&[bool]; 2] = [&[true, true], &[false, true, true]];
    let host = carrying(gold("round_robin", "round_robin"), carries);
    for prefill in &host.prefills[..] {
        assert!(prefill.set_overloaded(true));
    }
    let numbered = Constraints {
        target_worker: Some(0),
        ..Constraints::default()
    };
    let lent = [None, Some(&[0, 1, 2][..])];
    let [_, held] = taken(&host, MODEL, numbered, lent);
    assert_eq!(held, BTreeSet::from([1, 2]));
    let [_, plain] = taken(&host, PLAIN, numbered, lent);
    assert_eq!(plain, BTreeSet::from([0, 1, 2]));
}

/// With `shed_when_all_vetoed`, spare room outside the label set cannot prevent saturation.
#[test]
fn a_labelled_pair_whose_labelled_decodes_are_all_over_their_thresholds_is_shed_as_saturated() {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let binding = &mut document.bindings[0];
    binding.labels = vec!["tier=gold".into()];
    let mut overload = binding.overload.take().unwrap_or_default();
    overload.shed_when_all_vetoed = true;
    binding.overload = Some(overload);
    let carries: [&[bool]; 2] = [&[true, true], &[true, true, false]];
    let host = carrying(applied(document), carries);
    for decode in &host.decodes[..2] {
        assert!(decode.set_overloaded(true));
    }
    let decision = asked(&host, (MODEL, 0), Constraints::default(), [None, None]);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    assert_eq!(shed_on(&decision), (saturated, Some(PairSide::Decode)));
}

/// A pair over one prefill and one decode whose queues are over their limits, decided as its
/// gateway decides one behind a pick it gave up; `passed` says its controller admitted it.
fn decided_behind_a_pick(passed: bool) -> Decision {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let queued = json!([{ "limit": 4, "metrics": [{ "name": "load.queued" }] }]);
    let written = json!({ "load_limits": { "prefill": queued, "decode": queued } });
    let admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.view.max_report_age_ms = Some(15_000);
    let binding = &mut document.bindings[0];
    binding.admission = Some("batch".to_owned());
    let mut overload = binding.overload.take().unwrap_or_default();
    overload.shed_when_all_vetoed = true;
    binding.overload = Some(overload);
    let host = Host::under((applied(document), Arc::default()), 1, 1);
    let full = ["prefill", "decode"].map(|side| {
        let load = one_rank_load_reqs_only(90, 0.1, 1_000.0);
        (format!("grpc://{side}-0:9000"), load)
    });
    let classes = every(1, 1);
    let Asks(request, lists, _) = host.asks(&classes, false);
    let loads = LoadSnapshot::from_loads_for_test(full.into());
    let asks = Asks(request, lists, Some(loads));
    let stated = PlaceRequest {
        asked_again: true,
        passed,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists))
    };
    let made = Made::new(&host.engine, &stated, &[]);
    let mut whole = None;
    let own = host.engine.loaded();
    let decided = own.decide_into(&asks, Some(&made), || None, Instant::now, &mut whole);
    decided.expect("an answer");
    whole.expect("the pair's answer").0.decision
}

#[test]
fn a_pair_its_controller_admitted_is_placed_over_full_local_limits() {
    let decision = decided_behind_a_pick(true);
    assert!(decision.pick().is_some(), "placed: {decision:?}");
}

#[test]
fn a_pair_its_controller_did_not_admit_is_shed_over_full_local_limits() {
    let decision = decided_behind_a_pick(false);
    assert_eq!(shed_of(&decision).0, ShedReason::Saturated);
}

/// With `power_of_two` and eight workers per side, draws here write some of the sixteen rows.
fn written(host: &Host, model: &'static str) -> u32 {
    use crate::engine::records::RECORDS_WRITTEN;

    RECORDS_WRITTEN.with(|written| written.set(0));
    let decision = asked(host, (model, 5), Constraints::default(), [None, None]);
    assert!(decision.pick().is_some(), "a pair of {model}");
    RECORDS_WRITTEN.with(Cell::get)
}

/// A draw can sample any worker on a list, so labels disable draws for that binding alone.
#[test]
fn a_labelled_pair_is_asked_by_no_draw_and_another_bindings_pair_still_is() {
    let every: [&[bool]; 2] = [&[true; 8], &[true; 8]];
    let spec = gold("power_of_two", "power_of_two");
    let engine = spec.engine();
    assert!(engine.pairs_drawn(), "the other binding's pair draws");
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let drawn = |model| {
        let facts = RequestFacts { model, ..facts() };
        let asked = engine.pair_drawn_for::<false>(&facts, &unsaid, [8, 8], &plain);
        asked.is_some()
    };
    assert_eq!([MODEL, PLAIN].map(drawn), [false, true]);
    let host = carrying(gold("power_of_two", "power_of_two"), every);
    assert_eq!(written(&host, MODEL), 16, "the whole pass");
    assert!((1..16).contains(&written(&host, PLAIN)), "its draws");

    let mut alone = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    alone.bindings[0].labels = vec!["tier=gold".into()];
    assert!(!applied(alone).engine().pairs_drawn());

    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    let turns = PolicySpec::preset("round_robin").expect("a preset");
    document.profiles.extend(turns.profiles);
    let mut single = BindingSpec::default();
    single.matcher.model = "single-1".into();
    single.labels = vec!["tier=gold".into()];
    single.profile = Some("round_robin".into());
    document.bindings.insert(0, single);
    let spec = applied(document);
    assert!(spec.engine().holds_labels() && spec.engine().pairs_drawn());
    let host = carrying(spec, every);
    assert!((1..16).contains(&written(&host, MODEL)), "its draws");
}

#[test]
fn a_labelled_pair_that_its_canary_takes_is_held_to_its_labels() {
    let canaried = || {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        for side in ["prefill", "decode"] {
            let twin = document.profiles[side].clone();
            document.profiles.insert(format!("zz-{side}"), twin);
        }
        let binding = &mut document.bindings[0];
        binding.labels = vec!["tier=gold".into()];
        let sides = r#"{ "prefill": "zz-prefill", "decode": "zz-decode" }"#;
        let share = format!(r#"{{ "profile": {sides}, "percent": 100 }}"#);
        binding.canary = serde_json::from_str(&share).ok();
        assert!(binding.canary.is_some(), "the canary reads");
        document.generation = 3;
        document.view.labels = vec!["tier=gold".into()];
        let catalog = StageRegistry::builtin().holding_labels();
        let catalog = catalog.following_first_decisions();
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document")
    };
    let host = carrying(canaried(), [&[true, false, true], &[false, true, true]]);
    for seed in 0..32 {
        let decision = asked(&host, (MODEL, seed), Constraints::default(), [None, None]);
        let pair = decision.pick().and_then(|pick| pick.targets.first()?.pair);
        let taken = pair.expect("a pair").decode_placing.under_canary();
        assert!(taken, "seed {seed}: the canary's pair");
        let (prefill, decode) = host.picked(&decision);
        assert!([0, 2].contains(&prefill), "seed {seed}: prefill {prefill}");
        assert!([1, 2].contains(&decode), "seed {seed}: decode {decode}");
    }
    let none = carrying(canaried(), [&[true, true], &[false, false]]);
    let decision = asked(&none, (MODEL, 0), Constraints::default(), [None, None]);
    assert_eq!(shed_on(&decision), (NONE_CARRIES, Some(PairSide::Decode)));
}
