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
    let stalled = vec![0, 5, 63, 64, 200, 511];
    let mut by_slice = AscendingMask::new(&stalled);
    for p in [0, 0, 1, 5, 5, 62, 63, 64, 100, 200, 510, 511, 512] {
        let expected = stalled.binary_search(&p).is_ok();
        assert_eq!(by_slice.contains(p), expected, "slice at {p}");
    }
}

#[test]
fn ascending_mask_cheaper_distinguishes_dense_from_sparse() {
    assert!(!AscendingMask::cheaper(0, 10));
    assert!(!AscendingMask::cheaper(10, 0));
    assert!(!AscendingMask::cheaper(1, 4095));
    assert!(!AscendingMask::cheaper(16, 4095));
    assert!(AscendingMask::cheaper(512, 256));
    assert!(AscendingMask::cheaper(64, 32));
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
    assert_eq!(
        take_cursor_steps(),
        0,
        "sparse Healthy::retain must not scan stalled linearly"
    );

    let mut masked_kept = vec![4094u32];
    Healthy.retain(&facts, &candidates, &cx, &mut masked_kept);
    assert!(masked_kept.is_empty());
    assert_eq!(take_cursor_steps(), 0);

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
    assert_eq!(
        take_cursor_steps(),
        0,
        "sparse held pass must not scan stalled linearly"
    );

    let masked_one = [4094u32];
    let masked_cx = Constraints {
        places: Some(&masked_one),
        stalled: &stalled,
        held: &stalled,
        ..Constraints::default()
    };
    let _ = take_cursor_steps();
    let shed = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &masked_cx, &mut scratch);
    assert!(shed.pick().is_none());
    assert_eq!(
        take_cursor_steps(),
        0,
        "sparse masked held pass and all-vetoed check must not scan linearly"
    );
}
