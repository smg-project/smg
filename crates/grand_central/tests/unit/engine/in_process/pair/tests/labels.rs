//! A pair whose binding holds its workers to labels (`labels`).
//! Each side is decided among the workers of its own list that carry
//! them, ahead of the request's demand, and a side the labels leave
//! nobody sheds the pair under the labels' name. Beside those: what
//! stands ahead of that shed, a decode the request names by a number, a
//! list wholly over its thresholds, and a pair's draw.

use super::*;
use crate::document::spec::{BindingSpec, Bounds, ProfileNames};

/// No standing veto of the host on either list.
const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

/// A model of the binding that lists no label.
const PLAIN: &str = "plain-1";

/// The shed of a pair a side of which the labels left nobody.
const NONE_CARRIES: (ShedReason, &str) = (ShedReason::NoEndpoints, "binding-labels");

/// `document` with its view listing `tier=gold`, as a host that holds a
/// binding's labels applies it.
fn applied(mut document: PolicySpec) -> AppliedSpec {
    document.generation = 3;
    document.view.labels = vec!["tier=gold".into()];
    let catalog = StageRegistry::builtin().holding_labels();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document")
}

/// The pair presets under `prefill` and `decode` with two bindings. The
/// pair of [`MODEL`] is held to the workers that carry `tier=gold`, and
/// every other model's to none.
fn gold(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    let rest = document.bindings[0].clone();
    let mut held = rest.clone();
    held.matcher.model = MODEL.into();
    held.labels = vec!["tier=gold".into()];
    document.bindings = vec![held, rest];
    applied(document)
}

/// One side's list: a ready worker a place, which carries `tier=gold`
/// where `carries` says so.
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

/// A host under `spec` whose workers carry `tier=gold` where `carries`
/// says so: the prefills, then the decodes.
fn carrying(spec: AppliedSpec, carries: [&[bool]; 2]) -> Host {
    let prefills = side("prefill", WorkerType::Prefill, carries[0]);
    let decodes = side("decode", WorkerType::Decode, carries[1]);
    Host::over((spec, Arc::default()), prefills, decodes)
}

/// [`carrying`] under the stock rotation of each side, whose host says of
/// each worker whether it takes images: `sees` answers for a side, the
/// prefills' `0`, and a place of that side's list.
fn seeing(carries: [&[bool]; 2], sees: impl Fn(usize, usize) -> bool) -> Host {
    let mut host = carrying(gold("round_robin", "round_robin"), carries);
    let said = |side: usize, list: &Arc<[Arc<dyn Worker>]>| {
        let mut places = 0..;
        PublishedList::with_facts(Arc::clone(list), |_| FixedFacts {
            vision: sees(side, places.next().expect("a place")),
            ..FixedFacts::default()
        })
    };
    host.lists = [said(0, &host.prefills), said(1, &host.decodes)];
    host
}

/// One first decision of `host` for a request of `model` that states
/// `constraints`, drawing by `seed`, each side held to `places`.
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

/// What a decision that sheds is shed for, under which stage, and the
/// side it names.
fn shed_on(decision: &Decision) -> ((ShedReason, &'static str), Option<PairSide>) {
    (shed_of(decision), side_of(decision))
}

/// The places 32 requests of `model` take on each side: the prefills',
/// then the decodes'.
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

/// A pair that demands a worker that takes images.
fn pixels() -> Constraints<'static> {
    demanding(Demands {
        vision: true,
        ..Demands::default()
    })
}

/// A pair whose binding lists labels is decided among the workers of each
/// side that carry them: every pick names one of them on each side, and
/// each of them takes its turn. A pair of a binding that lists none takes
/// every worker of the same lists. The decode decided again behind a held
/// prefill is held to the decodes that carry them too.
#[test]
fn a_labelled_pair_is_decided_among_the_workers_of_each_side_that_carry_its_labels() {
    // Prefills 0 and 2 carry the label, and decodes 1 and 3.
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

/// The pair bindings a prompt's size chooses between list the same labels
/// here, and a pair is held to them under either: each of a pair's
/// decisions holds its sides to the labels of its request's own binding. A
/// long prompt and a short one both land on the workers that carry them,
/// each under its own binding's prefill profile, and so does the decode
/// decided again.
#[test]
fn a_pair_whose_binding_its_prompts_size_chooses_is_held_to_its_bindings_labels() {
    /// The fewest token ids of a prompt the first binding takes.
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
    // Prefills 1 and 3 carry the label, and decodes 0 and 2.
    let carries: [&[bool]; 2] = [&[false, true, false, true], &[true, false, true, false]];
    let host = carrying(applied(document), carries);
    // The profiles stand in the order of their names: `decode`, `long`,
    // `prefill`.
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

/// The labels cut first, among the places a pair's host states for a
/// side, and the request's demand is judged among the workers they left.
/// A side the labels leave somebody and the demand nobody is shed under
/// the demand's stage.
#[test]
fn a_labelled_pairs_places_and_demand_are_judged_among_the_workers_that_carry_its_labels() {
    // Every prefill carries the label and takes images. Decodes 0, 1 and
    // 3 carry it, and decodes 1, 2 and 3 take images.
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
    // The one decode its host leaves it carries the label and is blind.
    let blind = asked(&host, (MODEL, 0), pixels(), [None, Some(&[0])]);
    let unseen = (ShedReason::NoEndpoints, "vision");
    assert_eq!(shed_on(&blind), (unseen, Some(PairSide::Decode)));
}

/// A side the labels leave nobody sheds the pair with no endpoint under
/// the labels' name, and the shed names that side: the prefills' where
/// they leave each side nobody. So does a side whose workers that carry
/// them stand outside the places its host states.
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

/// Across a pair's sides the labels' shed goes ahead of a demand's: a
/// pair whose decodes the labels left nobody and whose prefills its
/// demand left nobody is shed under the labels' name, for the decodes.
/// The same request under a binding that lists no label is shed under
/// the demand's stage, for the prefills.
#[test]
fn the_labels_shed_goes_ahead_of_a_demands_across_a_pairs_sides() {
    // Each prefill carries the label and is blind. No decode carries it,
    // and each takes images.
    let carries: [&[bool]; 2] = [&[true, true], &[false, false]];
    let host = seeing(carries, |side, _| side == 1);
    let held = asked(&host, (MODEL, 0), pixels(), [None, None]);
    assert_eq!(shed_on(&held), (NONE_CARRIES, Some(PairSide::Decode)));
    let plain = asked(&host, (PLAIN, 0), pixels(), [None, None]);
    let unseen = (ShedReason::NoEndpoints, "vision");
    assert_eq!(shed_on(&plain), (unseen, Some(PairSide::Prefill)));
}

/// A number goes ahead of no demand's shed: a labelled pair that names its
/// decode by a number is shed under its demand's stage where the demand
/// leaves its prefills nobody, as the same request is under a binding that
/// lists no label.
#[test]
fn a_labelled_pairs_number_goes_ahead_of_no_demands_shed_of_its_prefills() {
    // Every worker carries the label. Each prefill is blind, and each
    // decode takes images.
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

/// Three requests the labels leave no worker are not theirs to name, and
/// each reads what a pair of a binding that lists none reads over the
/// same lists: one its records decline by name, one over a list of no
/// worker, and one a side of which its host already holds to no place.
#[test]
fn what_stands_ahead_of_the_labels_shed_reads_as_under_any_binding() {
    let both = |host: &Host, cx: Constraints<'_>, places: [Option<&[u32]>; 2]| {
        [MODEL, PLAIN].map(|model| shed_on(&asked(host, (model, 0), cx, places)))
    };
    let free = Constraints::default();
    // No worker carries the label, and the records decline the request.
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
    // A list of no worker, beside a prefill that carries the label and
    // beside one that does not.
    for carries in [true, false] {
        let alone = carrying(gold("round_robin", "round_robin"), [&[carries], &[]]);
        let [held, plain] = both(&alone, free, [None, None]);
        assert_eq!(held, plain, "the prefill carries the label: {carries}");
        assert_ne!(held.0, NONE_CARRIES);
    }
    // No decode carries the label, and their host holds them to no place.
    let unheld = carrying(gold("round_robin", "round_robin"), [&[true], &[false]]);
    let [held, plain] = both(&unheld, free, [None, Some(&[])]);
    assert_eq!(held, plain);
    assert_ne!(held.0, NONE_CARRIES);
    // Held to no place of its own, the same pair is the labels' to name.
    let whole = asked(&unheld, (MODEL, 0), free, [None, None]);
    assert_eq!(shed_on(&whole), (NONE_CARRIES, Some(PairSide::Decode)));
}

/// A labelled pair's request that names its decode by a number counts the
/// decodes its host states, whatever their labels, as the pair of a
/// binding that lists none counts them. It goes to the decode the number
/// reaches where that decode carries the labels, behind a prefill that
/// carries them, at its first decision and at its decode decided again. A
/// number that reaches a decode the labels leave out is shed with no
/// endpoint under the number's name, for the decodes, and so is a number
/// past the count.
#[test]
fn a_labelled_pairs_number_counts_the_decodes_its_labels_leave_out() {
    let numbered = |number: u32| Constraints {
        target_worker: Some(number),
        ..Constraints::default()
    };
    let under_target = (ShedReason::NoEndpoints, "target-worker");
    let missed = (under_target, Some(PairSide::Decode));
    // Prefill 1 carries the label, and decodes 1 and 2.
    let carries: [&[bool]; 2] = [&[false, true], &[false, true, true, false]];
    let host = carrying(gold("round_robin", "round_robin"), carries);
    let held = prefill_alone(worker_id(host.prefills[1].as_ref()));
    // The decodes' host lends every decode, then two of them.
    for lent in [&[0, 1, 2, 3][..], &[1, 3][..]] {
        let places = [None, Some(lent)];
        // The decode each number reaches among those lent, and one number
        // past them.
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
            // The pair of a binding that lists none takes the decode reached.
            if let Some(decode) = reached {
                let plain = asked(&host, (PLAIN, 0), numbered(number), places);
                assert_eq!(host.picked(&plain).1, decode, "{number} of {lent:?}, plain");
            }
        }
    }
}

/// A labelled pair's number counts the decodes its host states where the
/// binding's sessions rule places the decode side too. The engine runs
/// such a side over the single plan's buffers, the decode side's swapped
/// in for the run, and the places its number counts go with them. A
/// request with a session key goes to the decode its number reaches where
/// that decode carries the labels, by the rule's own run, at its first
/// decision and at its decode decided again. A number that reaches a
/// decode the labels leave out is shed under the number's name.
#[test]
fn a_labelled_pairs_number_counts_its_decodes_where_its_rule_places_the_decode_side() {
    use crate::document::spec::Assignment;

    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pair.expect("the pair presets");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.bindings[0].sessions.clone().expect("its rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
    rule.sides = Some(vec!["decode".to_owned()]);
    let rest = document.bindings[0].clone();
    let mut ruled = rest.clone();
    ruled.matcher.model = MODEL.into();
    ruled.labels = vec!["tier=gold".into()];
    ruled.sessions = Some(rule);
    document.bindings = vec![ruled, rest];
    // Prefill 1 carries the label, and decodes 1 and 2.
    let carries: [&[bool]; 2] = [&[false, true], &[false, true, true, false]];
    let host = carrying(applied(document), carries);
    let held = prefill_alone(worker_id(host.prefills[1].as_ref()));
    let missed = (
        (ShedReason::NoEndpoints, "target-worker"),
        Some(PairSide::Decode),
    );
    // The decodes' host lends every decode.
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

/// What answers ahead of a labelled pair's number. A side its labels leave
/// nobody sheds the pair under the labels' name, as it sheds a pair that
/// names no decode. A number beside no places is declined under the
/// number's name, as the pair of a binding that lists none is.
#[test]
fn a_labelled_pairs_number_is_counted_behind_its_labels_shed_and_beside_places_alone() {
    let numbered = Constraints {
        target_worker: Some(0),
        ..Constraints::default()
    };
    let lent = [None, Some(&[0, 1][..])];
    // No decode carries the label, then no prefill.
    let lists: [[&[bool]; 2]; 2] = [[&[true; 2], &[false; 2]], [&[false; 2], &[true; 2]]];
    for (carries, side) in lists.into_iter().zip([PairSide::Decode, PairSide::Prefill]) {
        let host = carrying(gold("round_robin", "round_robin"), carries);
        let decision = asked(&host, (MODEL, 0), numbered, lent);
        let left = (NONE_CARRIES, Some(side));
        assert_eq!(shed_on(&decision), left, "{carries:?}");
    }
    // Every worker carries the label, and the decodes' host states no place.
    let host = carrying(gold("round_robin", "round_robin"), [&[true; 2], &[true; 2]]);
    let declined = (ShedReason::PolicyDeclined, "target-worker");
    for model in [MODEL, PLAIN] {
        let decision = asked(&host, (model, 0), numbered, [None, None]);
        assert_eq!(shed_on(&decision), (declined, None), "{model}");
    }
}

/// A number beside no places is declined ahead of a demand's word, at the
/// pair's first decision and at its decode decided again. A labelled pair
/// is declined under the number's name where its demand leaves its
/// prefills nobody, and where the one decode that meets its demand carries
/// no label: a demand's cut states places, and the number is counted among
/// none that the labels never held. The pair of a binding that lists none
/// is declined the same way: its demand's cut would state places that its
/// decodes' host never lent.
#[test]
fn a_labelled_pairs_number_beside_no_places_is_declined_ahead_of_its_demand() {
    let numbered = Constraints {
        target_worker: Some(0),
        ..pixels()
    };
    let declined = ((ShedReason::PolicyDeclined, "target-worker"), None);
    let whole = [None, None];
    // Every worker carries the label. Each prefill is blind, and each
    // decode takes images.
    let blind = seeing([&[true, true], &[true, true]], |side, _| side == 1);
    // Each prefill carries the label and takes images. Decode 0 carries
    // the label and is blind. Decode 1 takes images and carries none.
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

/// A demand goes ahead of a labelled pair's number, and the number passes
/// over a decode the demand refuses, as under a binding that lists none.
/// Over two lent decodes that carry the labels, the second of which alone
/// meets the demand, number 0 reaches that one and number 1 reaches none.
/// Where the demand leaves the decodes that carry the labels nobody, the
/// pair is shed under the demand's stage, for the decodes, whatever its
/// number: the pair of a binding that lists none goes to the decode left.
#[test]
fn a_labelled_pairs_number_passes_over_a_decode_its_demand_refuses() {
    let numbered = |number: u32| Constraints {
        target_worker: Some(number),
        ..pixels()
    };
    let lent = [None, Some(&[0, 1][..])];
    let under_target = (ShedReason::NoEndpoints, "target-worker");
    let missed = (under_target, Some(PairSide::Decode));
    // Each prefill takes images, and decode 1 alone of the decodes.
    let sees = |side: usize, at: usize| side == 0 || at == 1;
    // Every worker carries the label.
    let host = seeing([&[true, true], &[true, true]], sees);
    for model in [MODEL, PLAIN] {
        let reached = asked(&host, (model, 0), numbered(0), lent);
        assert_eq!(host.picked(&reached).1, 1, "{model}");
        let past = asked(&host, (model, 0), numbered(1), lent);
        assert_eq!(shed_on(&past), missed, "{model}");
    }
    // Decode 0 carries the label, and decode 1 carries none.
    let host = seeing([&[true, true], &[true, false]], sees);
    let unseen = ((ShedReason::NoEndpoints, "vision"), Some(PairSide::Decode));
    for number in [0, 1] {
        let held = asked(&host, (MODEL, 0), numbered(number), lent);
        assert_eq!(shed_on(&held), unseen, "{number}");
    }
    let plain = asked(&host, (PLAIN, 0), numbered(0), lent);
    assert_eq!(host.picked(&plain).1, 1);
}

/// The pair's default for prefills that are all over their thresholds
/// reads no number. Under labels it pairs among the decodes that carry
/// them: it hands no decode the labels leave out, though the number counts
/// those too. The pair of a binding that lists none takes every decode its
/// host lent.
#[test]
fn a_labelled_pairs_default_under_a_number_hands_no_decode_its_labels_leave_out() {
    // Each prefill carries the label, and decodes 1 and 2.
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

/// Where every decode that carries a pair's labels is over its
/// thresholds, under a binding that sheds such a list, the pair is shed
/// as saturated under the overload veto's name, though a decode that does
/// not carry them has room: the pass judges the decodes the labels left
/// the pair, and none of them has room.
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

/// The records one first decision of `host` writes for a request of
/// `model`. The whole pass over 8 and 8 under a pick of two writes
/// sixteen, and a pair decided by its draws the rows they ask about: some
/// and never all.
fn written(host: &Host, model: &'static str) -> u32 {
    use crate::engine::records::RECORDS_WRITTEN;

    RECORDS_WRITTEN.with(|written| written.set(0));
    let decision = asked(host, (model, 5), Constraints::default(), [None, None]);
    assert!(decision.pick().is_some(), "a pair of {model}");
    RECORDS_WRITTEN.with(Cell::get)
}

/// A pair whose binding lists labels is asked by no draw: a draw asks
/// about any worker of its list. The binding says so itself. So beside it
/// the pair of a binding that lists none draws as it did, and so does a
/// pair under a document whose labelled binding is a single request's.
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

    // One labelled pair alone: no pair of the document draws.
    let mut alone = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    alone.bindings[0].labels = vec!["tier=gold".into()];
    assert!(!applied(alone).engine().pairs_drawn());

    // A single request's binding lists the label, ahead of the pair's.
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

/// A labelled pair that its binding's canary takes is held to its labels
/// as any pair of the binding is: the labels cut each list ahead of the
/// profiles that decide it, the canary's or the binding's own. Every pair
/// falls to the canary here and says so, and each side stands among the
/// workers that carry the label. A side the labels leave nobody sheds the
/// pair under their name still.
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
