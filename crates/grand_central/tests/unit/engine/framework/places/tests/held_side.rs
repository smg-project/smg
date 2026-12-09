//! The cases of a pair's side held to places that names no decode: the
//! one test of a row is asked over the rows at the places
//! ([`keep_side_held`](super::super::super::keep_side_held)), and what stays the
//! staged pass's still says its stage's name.

use super::*;
use crate::{
    document::spec::OverloadSpec,
    engine::{
        decision::{ShedReason, Target, PARTNERED, TARGET_WORKER},
        framework::PairPools,
    },
};

/// The stock pair of round robin on both sides, whose binding sheds a
/// pool that is all vetoed: a side no filter keeps a row of names its
/// stage.
fn turns() -> Engine {
    let mut spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    spec.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    spec.validate().expect("the presets build")
}

/// A ready row at `position` in the pair class `class`.
fn classed(position: u32, class: u32) -> Candidate {
    Candidate {
        pair_class: class,
        ..ready(position)
    }
}

/// The pair `engine` decides for `request` over the two pools, the decode
/// side under `decode_cx`.
fn decide(
    engine: &Engine,
    request: &RequestFacts<'_>,
    prefills: &[Candidate],
    decodes: &[Candidate],
    decode_cx: &Constraints<'_>,
) -> Decision {
    let pools = PairPools {
        prefills,
        decodes,
        ..PairPools::default()
    };
    let prefill_cx = Constraints::default();
    engine.decide_pair(
        request,
        &of(decodes),
        pools,
        &prefill_cx,
        decode_cx,
        &mut Scratch::new(),
    )
}

/// The reason and the stage of a shed.
fn shed_of(decision: &Decision) -> (ShedReason, &'static str) {
    match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("not a shed: {other:?}"),
    }
}

/// The decode each target of a pick names, best first.
fn decodes_of(decision: &Decision) -> Vec<u32> {
    let pick = decision.pick().expect("a pick");
    let decode = |target: &Target| target.pair.expect("a pair's target").decode_position;
    pick.targets.iter().map(decode).collect()
}

/// A decode side held to places is decided among the rows at them: over
/// many turns every pick names a decode at a place, each place takes
/// turns, and a place past the list's end names no row.
#[test]
fn a_held_side_is_decided_among_the_rows_at_its_places() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let decodes: Vec<Candidate> = (0..6).map(|at| classed(at, 1)).collect();
    let mut seen = [0u32; 6];
    for seed in 0..60 {
        let decision = decide(
            &engine,
            &facts(seed),
            &prefills,
            &decodes,
            &stating(&[1, 3, 4, 9]),
        );
        let named = decodes_of(&decision);
        assert!(named.iter().all(|at| [1, 3, 4].contains(at)), "{named:?}");
        seen[named[0] as usize] += 1;
    }
    assert_eq!(seen, [0, 20, 0, 20, 20, 0], "three places take the turns");
}

/// A pair whose decode side's places hold no decode of its prefill's
/// class is shed under `partnered`, as before: the prefill side is
/// narrowed to the prefills with a partner at those places, and holds
/// none. The stage of a decode side's own classes, `partners`, is held
/// beside the fold's law
/// (`a_sides_fold_keeps_the_rows_its_stages_leave`).
#[test]
fn a_pair_with_no_partner_at_its_decode_sides_places_is_shed_under_partnered() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let decodes = [classed(0, 1), classed(1, 2), classed(2, 2)];
    let decision = decide(&engine, &facts(1), &prefills, &decodes, &stating(&[1, 2]));
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, PARTNERED));
}

/// A side that names its decode by a number past its rows is shed under
/// `target-worker`, as before: such a side is asked no fold.
#[test]
fn a_held_side_that_names_a_decode_past_its_rows_is_shed_under_target_worker() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let decodes = [classed(0, 1), classed(1, 1), classed(2, 1)];
    let named = Constraints {
        target_worker: Some(2),
        ..stating(&[0, 1])
    };
    let decision = decide(&engine, &facts(1), &prefills, &decodes, &named);
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, TARGET_WORKER));
    // The number that reaches a row names that one decode.
    let named = Constraints {
        target_worker: Some(1),
        ..stating(&[0, 1])
    };
    let decision = decide(&engine, &facts(1), &prefills, &decodes, &named);
    assert_eq!(decodes_of(&decision), [1]);
}

/// A number its host counts over more places than the side's counts the
/// rows of the side's classes at those places, in the list's order, and
/// names the decode it reaches only at one of the side's places. A number
/// that reaches any other place is shed under `target-worker`, and so is
/// one past the count: a row of another class is not counted. The places
/// stand in the decision's scratch, where its door stated them, and the
/// constraints say that the number counts them. A later decision with the
/// same scratch whose constraints say no such word counts its side's own
/// places: it reads no place an earlier decision stated.
#[test]
fn a_number_counted_over_more_places_names_a_decode_at_the_sides_places_alone() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    // Decode 1 is of another class: the number passes it by.
    let decodes = [classed(0, 1), classed(1, 2), classed(2, 1), classed(3, 1)];
    let mut scratch = Scratch::new();
    let mut asked = |number, counted: bool| {
        let named = Constraints {
            target_worker: Some(number),
            counted,
            ..stating(&[2])
        };
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        if counted {
            scratch.count_among(&[0, 1, 2, 3]);
        }
        let (pool, prefill_cx) = (of(&decodes), Constraints::default());
        engine.decide_pair(&facts(1), &pool, pools, &prefill_cx, &named, &mut scratch)
    };
    assert_eq!(decodes_of(&asked(1, true)), [2]);
    for number in [0, 2, 3] {
        let missed = (ShedReason::NoEndpoints, TARGET_WORKER);
        assert_eq!(shed_of(&asked(number, true)), missed, "names {number}");
    }
    // The side's one place is its number's first.
    assert_eq!(decodes_of(&asked(0, false)), [2], "its own places");
    let missed = (ShedReason::NoEndpoints, TARGET_WORKER);
    assert_eq!(shed_of(&asked(1, false)), missed, "past its own places");
}

/// A side none of whose rows at its places a filter keeps names the stage
/// that emptied it, as before, though a row outside the places stands:
/// the one test of a row keeps none, and the staged pass says the stage.
#[test]
fn a_held_side_no_filter_keeps_a_row_of_names_the_stage_that_emptied_it() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let down = |position: u32| Candidate {
        health: Health::default(),
        ..classed(position, 1)
    };
    let decodes = [classed(0, 1), down(1), down(2)];
    let held = decide(&engine, &facts(1), &prefills, &decodes, &stating(&[1, 2]));
    let (reason, stage) = shed_of(&held);
    assert_eq!(reason, ShedReason::NoEndpoints);
    assert_eq!(stage, "healthy", "the stage that emptied the side");
    // Held to the place that stands, the pair is placed there.
    let placed = decide(&engine, &facts(1), &prefills, &decodes, &stating(&[0, 1]));
    assert_eq!(decodes_of(&placed)[0], 0);
}

/// A side held to places whose every worker the request tried is handed
/// one of them again: the filter of tried workers is soft and steps aside
/// where it would leave nobody. The one test of a row keeps none of such
/// a side, and the staged pass answers.
#[test]
fn a_held_side_whose_every_place_was_tried_is_handed_one_of_them_again() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let decodes = [classed(0, 1), classed(1, 1), classed(2, 1)];
    let tried = [decodes[1].id, decodes[2].id];
    let request = RequestFacts {
        attempt: 1,
        tried: &tried,
        ..facts(3)
    };
    let decision = decide(&engine, &request, &prefills, &decodes, &stating(&[1, 2]));
    let named = decodes_of(&decision);
    assert!(
        !named.is_empty() && named.iter().all(|at| [1, 2].contains(at)),
        "{named:?}"
    );
}
