//! For an unnumbered decode, `keep_side_held` tests rows at the held places. If the fold keeps
//! none, the staged pass can relax a soft filter or identify the stage that emptied the side.

use super::*;
use crate::{
    document::spec::OverloadSpec,
    engine::{
        decision::{ShedReason, Target, PARTNERED, TARGET_WORKER},
        framework::PairPools,
    },
};

fn turns() -> Engine {
    let mut spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    spec.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    spec.validate().expect("the presets build")
}

fn classed(position: u32, class: u32) -> Candidate {
    Candidate {
        pair_class: class,
        ..ready(position)
    }
}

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

/// A place past the decode list contributes no row.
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

/// `partnered` narrows prefills to those with a partner at the held places.
/// The decode side's `partners` stage is covered by `a_sides_fold_keeps_the_rows_its_stages_leave`.
#[test]
fn a_pair_with_no_partner_at_its_decode_sides_places_is_shed_under_partnered() {
    let engine = turns();
    let prefills = [classed(0, 1)];
    let decodes = [classed(0, 1), classed(1, 2), classed(2, 2)];
    let decision = decide(&engine, &facts(1), &prefills, &decodes, &stating(&[1, 2]));
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, PARTNERED));
}

/// A numbered decode bypasses the fold, even when the number is out of range.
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
    let named = Constraints {
        target_worker: Some(1),
        ..stating(&[0, 1])
    };
    let decision = decide(&engine, &facts(1), &prefills, &decodes, &named);
    assert_eq!(decodes_of(&decision), [1]);
}

/// With `counted`, number rows of matching classes in list order over the host's places in scratch.
/// If a held row matches, numbers past the count or outside held places fail at `target-worker`.
#[test]
fn a_number_counted_over_more_places_names_a_decode_at_the_sides_places_alone() {
    let engine = turns();
    let prefills = [classed(0, 1)];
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
    // Without `counted`, count the side's own places and ignore earlier places in scratch.
    assert_eq!(decodes_of(&asked(0, false)), [2], "its own places");
    let missed = (ShedReason::NoEndpoints, TARGET_WORKER);
    assert_eq!(shed_of(&asked(1, false)), missed, "past its own places");
}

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
    let placed = decide(&engine, &facts(1), &prefills, &decodes, &stating(&[0, 1]));
    assert_eq!(decodes_of(&placed)[0], 0);
}

/// The tried filter is soft. It steps aside if it would exclude every remaining row.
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
