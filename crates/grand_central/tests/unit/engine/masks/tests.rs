use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        framework::{Filter, Scratch},
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts, WorkerId},
    },
    stages::filters::Healthy,
};

fn pool(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            position: i as u32,
            id: WorkerId((i as u64) * 17 + 3),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect()
}

#[test]
fn ascending_mask_matches_binary_search() {
    let empty: [u32; 0] = [];
    let mut empty_mask = AscendingMask::new(&empty);
    assert!(!empty_mask.contains(0));

    let single = [7u32];
    let mut single_mask = AscendingMask::new(&single);
    for p in [0, 6, 7, 7, 8] {
        assert_eq!(single_mask.contains(p), p == 7, "single at {p}");
    }

    let stalled = vec![0, 5, 5, 63, 64, 200, 511];
    let mut by_slice = AscendingMask::new(&stalled);
    for p in [0, 0, 1, 5, 5, 62, 63, 64, 100, 200, 510, 511, 512] {
        let expected = stalled.binary_search(&p).is_ok();
        assert_eq!(by_slice.contains(p), expected, "slice at {p}");
    }

    let dense: Vec<u32> = (0..1024).filter(|&i| i % 5 != 2).collect();
    for stride in [1usize, 2, 3, 4, 5, 7, 16, 64] {
        let mut cursor = AscendingMask::new(&dense);
        for p in (0u32..1030).step_by(stride) {
            let expected = dense.binary_search(&p).is_ok();
            assert_eq!(cursor.contains(p), expected, "stride {stride} at {p}");
        }
    }
}

#[test]
fn healthy_retain_and_folded_pass_match_row_wise_keep_for_stalled_pools() {
    let candidates = pool(512);
    let stalled: Vec<u32> = (0..512).step_by(2).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };

    let _ = take_cursor_steps();
    let mut kept_asc: Vec<u32> = (0..512).collect();
    Healthy.retain(&facts, &candidates, &cx, &mut kept_asc);
    assert!(
        take_cursor_steps() > 0,
        "dense retain uses ascending cursor"
    );
    let expected: Vec<u32> = (0..512)
        .filter(|&i| Healthy.keep(&facts, &candidates[i as usize], &cx))
        .collect();
    assert_eq!(kept_asc, expected);

    let mut kept_rev: Vec<u32> = (0..512).rev().collect();
    Healthy.retain(&facts, &candidates, &cx, &mut kept_rev);
    kept_rev.reverse();
    assert_eq!(kept_rev, expected);

    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let _ = take_cursor_steps();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    assert!(
        take_cursor_steps() > 0,
        "dense folded pass uses ascending cursor"
    );
    let pick = decision.pick().expect("survivors remain");
    assert_eq!(pick.trace.survivors.get(), Some(expected.len() as u32));
    let picked_id = pick.targets.first().expect("a target").id;
    assert!(expected
        .iter()
        .any(|&i| candidates[i as usize].id == picked_id));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "out of order")]
fn ascending_mask_panics_on_out_of_order_query_in_debug() {
    let stalled = [0, 5];
    let mut mask = AscendingMask::new(&stalled);
    assert!(mask.contains(5));
    let _ = mask.contains(0);
}

#[test]
fn sparse_selections_skip_linear_cursor_scan() {
    let n = 4096;
    let candidates = pool(n);
    let stalled: Vec<u32> = (0..4095).collect();
    let facts = RequestFacts::default();
    let one = [4095u32];
    let cx = Constraints {
        places: Some(&one),
        stalled: &stalled,
        ..Constraints::default()
    };

    let _ = take_cursor_steps();
    let mut kept = vec![4095u32];
    Healthy.retain(&facts, &candidates, &cx, &mut kept);
    assert_eq!(kept, vec![4095]);
    let steps = take_cursor_steps();
    assert!(
        steps <= 32,
        "sparse Healthy::retain must not scan stalled linearly (took {steps} steps)"
    );

    let mut masked_kept = vec![4094u32];
    Healthy.retain(&facts, &candidates, &cx, &mut masked_kept);
    assert!(masked_kept.is_empty());
    let steps = take_cursor_steps();
    assert!(
        steps <= 32,
        "sparse masked Healthy::retain must not scan stalled linearly (took {steps} steps)"
    );

    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let _ = take_cursor_steps();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let pick = decision.pick().expect("unmasked place survives");
    assert_eq!(
        pick.targets.first().expect("a target").id,
        candidates[4095].id
    );
    let steps = take_cursor_steps();
    assert!(
        steps <= 32,
        "sparse held pass must not scan stalled linearly (took {steps} steps)"
    );

    let mut masked_candidates = pool(n);
    masked_candidates[4094].health.stalled = true;
    let masked_one = [4094u32];
    let masked_cx = Constraints {
        places: Some(&masked_one),
        stalled: &stalled,
        held: &stalled,
        ..Constraints::default()
    };
    let _ = take_cursor_steps();
    let shed = applied.engine().decide(
        &facts,
        &pool_facts,
        &masked_candidates,
        &masked_cx,
        &mut scratch,
    );
    assert!(shed.pick().is_none());
    let steps = take_cursor_steps();
    assert!(
        steps <= 64,
        "sparse masked held pass and all-vetoed check must not scan linearly (took {steps} steps)"
    );
}

#[test]
fn short_circuited_held_pass_avoids_linear_stalled_scan() {
    let n = 8192;
    let mut candidates = pool(n);
    for c in &mut candidates[1..511] {
        c.health.healthy = false;
    }
    let places: Vec<u32> = (0..511).chain(std::iter::once(8191)).collect();
    let stalled: Vec<u32> = (1..4601).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        places: Some(&places),
        stalled: &stalled,
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let _ = take_cursor_steps();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let steps = take_cursor_steps();
    let pick = decision.pick().expect("rows 0 and 8191 survive");
    assert_eq!(pick.trace.survivors.get(), Some(2));
    assert!(
        steps <= 64,
        "short-circuited held pass must not scan 4600 stalled entries linearly (took {steps} steps)"
    );
}

#[test]
fn short_circuited_all_vetoed_own_check_avoids_linear_held_scan() {
    let n = 4096;
    let mut control_candidates = pool(n);
    for c in &mut control_candidates {
        c.health.healthy = false;
    }
    let mut candidates = control_candidates.clone();
    candidates[4094].health.healthy = true;
    candidates[4094].health.stalled = true;
    let stalled: Vec<u32> = (0..4095).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        stalled: &stalled,
        held: &stalled,
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let _ = take_cursor_steps();
    let control =
        applied
            .engine()
            .decide(&facts, &pool_facts, &control_candidates, &cx, &mut scratch);
    let control_steps = take_cursor_steps();
    assert!(control.pick().is_none());

    let _ = take_cursor_steps();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let steps = take_cursor_steps();
    assert!(decision.pick().is_none());
    let own_steps = steps.saturating_sub(control_steps);
    assert!(
        steps > control_steps && own_steps <= 32,
        "all-vetoed own() check must seek held logarithmically (delta {own_steps} steps: {steps} vs control {control_steps})"
    );
}

#[test]
fn strided_held_pass_avoids_suffix_binary_search_per_row() {
    let n = 4097;
    let candidates = pool(n);
    let stalled: Vec<u32> = (0..4096).collect();
    let places: Vec<u32> = (0..n as u32).step_by(4).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        places: Some(&places),
        stalled: &stalled,
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let _ = take_cursor_steps();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let steps = take_cursor_steps();
    let pick = decision.pick().expect("row 4096 is unmasked");
    assert_eq!(
        pick.targets.first().expect("a target").id,
        candidates[4096].id
    );
    assert!(
        steps <= 5_000,
        "stride-4 held pass must stay linear rather than binary-searching the full suffix per row (took {steps} steps)"
    );

    // Also verify stride-5 queries that miss the exact gallop probe stay O(n).
    let mut mask = AscendingMask::new(&stalled);
    let _ = take_cursor_steps();
    for p in (0..4097u32).step_by(5) {
        assert_eq!(mask.contains(p), p < 4096);
    }
    let stride5_steps = take_cursor_steps();
    assert!(
        stride5_steps <= 7_000,
        "stride-5 cursor walk must stay linear (took {stride5_steps} steps)"
    );
}

#[test]
fn ascending_mask_long_jump_uses_logarithmic_steps() {
    let stalled: Vec<u32> = (0..4095).collect();
    let mut mask = AscendingMask::new(&stalled);
    let _ = take_cursor_steps();
    assert!(mask.contains(4094));
    let steps = take_cursor_steps();
    assert!(
        steps <= 32,
        "long jump in AscendingMask should re-seek logarithmically (took {steps} steps)"
    );
    assert!(!mask.contains(4095));

    // Also test a long jump that does not land on the final gallop probe.
    let mut mask = AscendingMask::new(&stalled);
    let _ = take_cursor_steps();
    assert!(mask.contains(3000));
    let steps = take_cursor_steps();
    assert!(
        steps <= 32,
        "interior long jump in AscendingMask should stay logarithmic (took {steps} steps)"
    );
}
