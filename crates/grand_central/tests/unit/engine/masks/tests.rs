use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        framework::{Filter, Scratch},
        view::{Candidate, Health, PoolFacts, RequestFacts, WorkerId},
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
fn veto_masks_answer_as_sorted_slices_and_reject_replaced_slices() {
    let stalled = vec![0, 1, 63, 64, 127, 128, 511];
    let held = vec![1, 64, 511];
    let ptr = install_veto_masks(&stalled, &held);

    let cx = Constraints {
        stalled: &stalled,
        held: &held,
        masked_bits: true,
        ..Constraints::default()
    };
    assert_eq!(tls::contains_stalled(cx.stalled, 64), Some(true));
    assert_eq!(tls::contains_stalled(cx.stalled, 65), Some(false));
    for p in 0..520 {
        assert_eq!(cx.masks(p), stalled.binary_search(&p).is_ok(), "pos {p}");
    }

    // Swapping `stalled` to `cx.held` (as `lifted_cx` does when lifting doubt)
    // resolves the held bitset automatically.
    let lifted = Constraints {
        stalled: cx.held,
        ..cx
    };
    assert_eq!(tls::contains_stalled(lifted.stalled, 64), Some(true));
    assert_eq!(tls::contains_stalled(lifted.stalled, 0), Some(false));
    for p in 0..520 {
        assert_eq!(lifted.masks(p), held.binary_search(&p).is_ok(), "pos {p}");
    }

    // Replacing `stalled` with an unrelated slice falls back rather than reading stale bits.
    let other = vec![2, 65, 510];
    let replaced = Constraints {
        stalled: &other,
        ..cx
    };
    assert!(tls::contains_stalled(replaced.stalled, 64).is_none());
    for p in 0..520 {
        assert_eq!(
            replaced.masks(p),
            other.binary_search(&p).is_ok(),
            "pos {p}"
        );
    }

    // Clearing `stalled` to empty never reads the mask.
    let empty = Constraints { stalled: &[], ..cx };
    assert!(!empty.masks(0));
    assert!(!empty.masks(64));

    // Reusing and clearing the installed slot removes stale bits.
    clear_veto_masks(ptr);
    assert!(tls::contains_stalled(&stalled, 64).is_none());
    let next = vec![3, 129];
    let next_ptr = install_veto_masks(&next, &[]);
    let reused = Constraints {
        stalled: &next,
        held: &[],
        masked_bits: true,
        ..Constraints::default()
    };
    assert_eq!(tls::contains_stalled(reused.stalled, 129), Some(true));
    assert!(!reused.masks(0) && !reused.masks(64) && reused.masks(3) && reused.masks(129));
    clear_veto_masks(next_ptr);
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
fn healthy_retain_and_folded_pass_match_row_wise_keep_for_stalled_pools() {
    let candidates = pool(512);
    let stalled: Vec<u32> = (0..512).step_by(2).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };

    let mut kept_asc: Vec<u32> = (0..512).collect();
    Healthy.retain(&facts, &candidates, &cx, &mut kept_asc);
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
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let pick = decision.pick().expect("survivors remain");
    assert_eq!(pick.trace.survivors.get(), Some(expected.len() as u32));
    let picked_id = pick.targets.first().expect("a target").id;
    assert!(expected
        .iter()
        .any(|&i| candidates[i as usize].id == picked_id));
}
