use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        framework::{Filter, Scratch},
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts},
    },
    stages::filters::NotTried,
};

fn pool(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            position: i as u32,
            id: WorkerId(if i == 0 { 0 } else { (i as u64) * 17 + 3 }),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect()
}

#[test]
fn id_set_handles_zero_duplicates_and_reuse() {
    let mut set = IdSet::new();
    let ids: Vec<WorkerId> = (0..64).chain(32..96).map(|i| WorkerId(i * 3)).collect();
    set.fill(&ids);
    for id in 0..320 {
        let expected = id < 96 * 3 && id % 3 == 0;
        assert_eq!(set.contains(WorkerId(id)), expected, "id {id}");
    }

    let small = [WorkerId(7), WorkerId(11), WorkerId(7)];
    set.fill(&small);
    assert!(!set.contains(WorkerId(0)));
    assert!(set.contains(WorkerId(7)));
    assert!(set.contains(WorkerId(11)));
    assert!(!set.contains(WorkerId(3)));
    assert!(!set.contains(WorkerId(9)));
}

#[test]
fn not_tried_retain_and_folded_pass_match_row_wise_keep_for_large_exclusions() {
    let candidates = pool(512);
    let tried: Vec<WorkerId> = candidates.iter().step_by(7).map(|c| c.id).collect();
    let excluded: Vec<WorkerId> = candidates
        .iter()
        .skip(3)
        .step_by(11)
        .map(|c| c.id)
        .collect();

    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };

    let mut kept: Vec<u32> = (0..512).collect();
    NotTried.retain(&facts, &candidates, &cx, &mut kept);
    let expected: Vec<u32> = (0..512)
        .filter(|&i| NotTried.keep(&facts, &candidates[i as usize], &cx))
        .collect();
    assert_eq!(kept, expected);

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

#[test]
fn id_set_spreads_ids_differing_only_in_upper_bits() {
    let ids: Vec<WorkerId> = (1..=4_096u64).map(|n| WorkerId(n << 48)).collect();
    let mask = (ids.len() * 2).next_power_of_two() - 1;
    let mut seen = std::collections::HashSet::with_capacity(ids.len());
    for &WorkerId(raw) in &ids {
        seen.insert(IdSet::slot_of(raw, mask));
    }
    assert!(
        seen.len() > ids.len() / 2,
        "high-bit WorkerIds collapsed to {} initial slot(s) out of {}",
        seen.len(),
        mask + 1
    );

    let mut set = IdSet::new();
    set.fill(&ids);
    for &id in &ids {
        assert!(set.contains(id), "missing inserted high-bit {id:?}");
    }
    for n in 4_097..=4_200u64 {
        assert!(
            !set.contains(WorkerId(n << 48)),
            "false positive for high-bit {n}"
        );
    }
}

#[test]
fn held_places_lead_fallback_builds_id_set_once() {
    let candidates = pool(16);
    let places: Vec<u32> = (0..10).collect();
    let tried: Vec<WorkerId> = candidates[..5].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(
        fills, 1,
        "held-places lead fallback rebuilt IdSet {fills} times in one decision"
    );
    let pick = decision.pick().expect("untried survivors remain");
    let picked_id = pick.targets.first().expect("a target").id;
    assert!(!tried.contains(&picked_id));
    assert!(places
        .iter()
        .any(|&p| candidates[p as usize].id == picked_id));

    // Mutate the same buffer in place across a second decision to ensure the
    // dropped scope does not leave a stale pointer-matched index behind.
    let mut tried_buf = tried;
    tried_buf.copy_from_slice(&candidates[5..10].iter().map(|c| c.id).collect::<Vec<_>>());
    let facts_second = RequestFacts {
        tried: &tried_buf,
        ..RequestFacts::default()
    };
    let before_second = id_set_fill_count();
    let second =
        applied
            .engine()
            .decide(&facts_second, &pool_facts, &candidates, &cx, &mut scratch);
    let second_fills = id_set_fill_count() - before_second;
    assert_eq!(second_fills, 1, "second decision must rebuild for new IDs");
    let second_pick = second.pick().expect("first five places are now untried");
    let second_id = second_pick.targets.first().expect("a target").id;
    assert!(!tried_buf.contains(&second_id));
}

#[test]
fn overloaded_held_places_lifted_fallback_reuses_nested_id_set() {
    let mut candidates = pool(16);
    for c in &mut candidates[..10] {
        c.health.overloaded = true;
    }
    let places: Vec<u32> = (0..10).collect();
    let first_five: Vec<WorkerId> = candidates[..5].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &first_five,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        places: Some(&places),
        excluded: &first_five,
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(
        fills, 2,
        "lifted held-places fallback rebuilt nested IdSet ({fills} fills instead of 2)"
    );
    let pick = decision.pick().expect("lifted pass keeps unexcluded rows");
    let picked_id = pick.targets.first().expect("a target").id;
    assert!(!first_five.contains(&picked_id));
    assert!(places[5..]
        .iter()
        .any(|&p| candidates[p as usize].id == picked_id));
}

#[test]
fn successive_veto_lifts_reuse_excluded_id_set() {
    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [not-overloaded, healthy, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
"#,
    )
    .expect("spec parses");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");

    let mut candidates = pool(16);
    for c in &mut candidates[..10] {
        c.health.overloaded = true;
        c.health.stalled = true;
    }
    let places: Vec<u32> = (0..10).collect();
    let tried = [candidates[0].id];
    let excluded: Vec<WorkerId> = candidates[1..6].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        places: Some(&places),
        excluded: &excluded,
        ..Constraints::default()
    };
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(
        fills, 1,
        "successive veto lifts rebuilt excluded IdSet ({fills} fills instead of 1)"
    );
    let pick = decision
        .pick()
        .expect("liveness lift keeps unexcluded rows");
    let picked_id = pick.targets.first().expect("a target").id;
    assert!(!excluded.contains(&picked_id));
    assert!(places
        .iter()
        .any(|&p| candidates[p as usize].id == picked_id));
}

#[test]
fn shed_judgment_after_doubted_reuses_both_id_sets() {
    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
    overload: { shed_when_all_vetoed: true }
"#,
    )
    .expect("spec parses");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");

    let mut candidates = pool(16);
    for c in &mut candidates[..10] {
        c.health.overloaded = true;
        c.health.stalled = true;
        c.has_capacity = false;
    }
    let places: Vec<u32> = (0..10).collect();
    let tried: Vec<WorkerId> = candidates[..5].iter().map(|c| c.id).collect();
    let excluded: Vec<WorkerId> = candidates[5..10].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        places: Some(&places),
        excluded: &excluded,
        ..Constraints::default()
    };
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(
        fills, 2,
        "shed judgment after doubted rebuilt IdSet ({fills} fills instead of 2)"
    );
    assert!(decision.pick().is_none(), "no worker has capacity");
}

#[test]
fn out_of_order_tried_scope_drop_clears_cached_slices() {
    let mut tried = vec![
        WorkerId(1),
        WorkerId(2),
        WorkerId(3),
        WorkerId(4),
        WorkerId(5),
    ];
    let excluded = vec![
        WorkerId(10),
        WorkerId(11),
        WorkerId(12),
        WorkerId(13),
        WorkerId(14),
    ];
    let outer = TriedScope::enter(&tried, &excluded);
    with_id_sets(&tried, &excluded, |ids| {
        let ids = ids.expect("sets available");
        assert!(ids.contains(WorkerId(1), &tried, &excluded));
        assert!(!ids.contains(WorkerId(21), &tried, &excluded));
    });
    let inner = TriedScope::enter(&[], &excluded);
    drop(outer);

    tried.copy_from_slice(&[
        WorkerId(21),
        WorkerId(22),
        WorkerId(23),
        WorkerId(24),
        WorkerId(25),
    ]);
    with_id_sets(&tried, &excluded, |ids| {
        let ids = ids.expect("sets available");
        assert!(
            ids.contains(WorkerId(21), &tried, &excluded),
            "stale IdSet survived out-of-order outer TriedScope drop"
        );
        assert!(
            !ids.contains(WorkerId(1), &tried, &excluded),
            "old ID stayed cached after out-of-order outer TriedScope drop"
        );
    });
    drop(inner);
}

#[test]
fn overloaded_unheld_lifted_fold_fallback_reuses_excluded_id_set() {
    let mut candidates = pool(10);
    for c in &mut candidates {
        c.health.overloaded = true;
    }
    let tried = [candidates[0].id];
    let excluded: Vec<WorkerId> = candidates[1..].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints {
        stalled: &[0],
        excluded: &excluded,
        ..Constraints::default()
    };
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(
        fills, 1,
        "unheld lifted fold and staged fallback rebuilt excluded IdSet ({fills} fills instead of 1)"
    );
    assert!(
        decision.pick().is_some(),
        "lifted pass falls back through soft NotTried to pick among unmasked workers"
    );
}
