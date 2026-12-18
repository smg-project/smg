use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        framework::{
            EncodeItems, EncodePlaced, EncodePool, EncoderFacts, Filter, PairPools, Scratch,
        },
        view::{Candidate, Constraints, Health, Identity, Phase, PoolFacts, RequestFacts, Role},
        PairSide, PartnerClasses,
    },
    stages::{filters::NotTried, StageRegistry},
    Draw,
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
fn exclusions_and_scratch_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<IdSet>();
    assert_send_sync::<Exclusions>();
    assert_send_sync::<Scratch>();
}

#[test]
fn id_set_handles_zero_duplicates_and_reuse() {
    let mut set = IdSet::default();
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
    let before = id_set_fill_count();
    let decision = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let fills = id_set_fill_count() - before;
    assert_eq!(fills, 2, "folded pass should index tried and excluded once");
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
    let mut seen = HashSet::with_capacity(ids.len());
    for &WorkerId(raw) in &ids {
        seen.insert(IdSet::slot_of(raw, mask));
    }
    assert!(
        seen.len() > ids.len() / 2,
        "high-bit WorkerIds collapsed to {} initial slot(s) out of {}",
        seen.len(),
        mask + 1
    );

    let mut set = IdSet::default();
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

    // Mutate the same buffer in place across a second decision to ensure entry
    // reset prevents serving stale pointer-matched IDs.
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
    let pick = decision
        .pick()
        .expect("lifted pass falls back through soft NotTried to pick among unmasked workers");
    assert_eq!(pick.trace.survivors.get(), Some(9));
    let picked_id = pick.targets.first().expect("a target").id;
    assert_ne!(picked_id, candidates[0].id);
}

#[test]
fn reentrant_host_filter_decision_fills_each_decision_once() {
    #[derive(Debug)]
    struct ReentrantSoft {
        inner: Arc<AppliedSpec>,
        inner_fills: Arc<AtomicUsize>,
    }

    impl Filter for ReentrantSoft {
        fn name(&self) -> &'static str {
            "reentrant-soft"
        }

        fn soft(&self) -> bool {
            true
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn retain(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            let mut inner_candidates = pool(10);
            for c in &mut inner_candidates {
                c.health.overloaded = true;
            }
            let inner_tried = [inner_candidates[0].id];
            let inner_excluded: Vec<WorkerId> =
                inner_candidates[1..].iter().map(|c| c.id).collect();
            let inner_facts = RequestFacts {
                tried: &inner_tried,
                ..RequestFacts::default()
            };
            let inner_cx = Constraints {
                stalled: &[0],
                excluded: &inner_excluded,
                ..Constraints::default()
            };
            let inner_pool = PoolFacts {
                pool_size: inner_candidates.len() as u32,
                ..PoolFacts::default()
            };
            let mut inner_scratch = Scratch::new();
            let before = id_set_fill_count();
            let decision = self.inner.engine().decide(
                &inner_facts,
                &inner_pool,
                &inner_candidates,
                &inner_cx,
                &mut inner_scratch,
            );
            self.inner_fills
                .store(id_set_fill_count() - before, Ordering::Relaxed);
            let pick = decision.pick().expect("inner fallback picks");
            assert_eq!(pick.trace.survivors.get(), Some(9));
            let picked_id = pick.targets.first().expect("inner target").id;
            assert_ne!(picked_id, inner_candidates[0].id);
        }
    }

    let inner_spec = PolicySpec::preset("least_load").expect("preset validates");
    let inner_applied = Arc::new(AppliedSpec::validate(&inner_spec).expect("inner validates"));
    let inner_fills = Arc::new(AtomicUsize::new(usize::MAX));
    let observed = Arc::clone(&inner_fills);

    let mut registry = StageRegistry::builtin();
    registry
        .filter("reentrant-soft", move || {
            Box::new(ReentrantSoft {
                inner: Arc::clone(&inner_applied),
                inner_fills: Arc::clone(&observed),
            })
        })
        .expect("register host filter");

    // Two `not-tried` stages around `reentrant-soft` prove the inner decision
    // neither blocks reuse inside itself nor clobbers the outer decision's slot.
    let outer_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-tried, reentrant-soft, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
"#,
    )
    .expect("outer spec parses");
    let outer = AppliedSpec::validate_in(&outer_spec, &registry, &[]).expect("outer validates");

    let candidates = pool(16);
    let tried: Vec<WorkerId> = candidates[..5].iter().map(|c| c.id).collect();
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let decision = outer
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    let total_fills = id_set_fill_count() - before;

    assert_eq!(
        inner_fills.load(Ordering::Relaxed),
        1,
        "nested decision must fill its own excluded IdSet once"
    );
    assert_eq!(
        total_fills, 2,
        "outer and nested decisions must each fill once (got {total_fills})"
    );
    let pick = decision.pick().expect("outer picks untried survivor");
    assert_eq!(pick.trace.survivors.get(), Some(11));
    let picked_id = pick.targets.first().expect("outer target").id;
    assert!(!tried.contains(&picked_id));
}

#[test]
fn randomized_candidate_sets_match_row_wise_not_tried() {
    #[derive(Debug)]
    struct KeepAll;
    impl Filter for KeepAll {
        fn name(&self) -> &'static str {
            "keep-all"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    let mut registry = StageRegistry::builtin();
    registry
        .filter("keep-all", || Box::new(KeepAll))
        .expect("register keep-all");

    let folded_spec = PolicySpec::preset("least_load").expect("preset validates");
    let folded_engine = AppliedSpec::validate(&folded_spec).expect("validates");

    let staged_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-overloaded, keep-all, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
"#,
    )
    .expect("staged spec parses");
    let staged_engine = AppliedSpec::validate_in(&staged_spec, &registry, &[]).expect("validates");

    let pair_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  side:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: side, decode: side }
"#,
    )
    .expect("pair spec parses");
    let pair_engine = AppliedSpec::validate(&pair_spec).expect("pair validates");

    let staged_pair_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  side:
    filter: [healthy, not-overloaded, keep-all, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: side, decode: side }
"#,
    )
    .expect("staged pair spec parses");
    let staged_pair_engine =
        AppliedSpec::validate_in(&staged_pair_spec, &registry, &[]).expect("validates");

    let mut draw = Draw::new(0x5EED_CAFE_1207_6001);
    let mut scratch = Scratch::new();
    let mut staged_scratch = Scratch::new();
    let mut pair_scratch = Scratch::new();
    let mut staged_pair_scratch = Scratch::new();

    for case in 0..80 {
        let n = match case % 5 {
            0 => 6,
            1 => 12,
            2 => 32,
            3 => 96,
            _ => 256,
        };
        let candidates: Vec<Candidate> = (0..n)
            .map(|i| {
                let raw = match i % 11 {
                    0 if i == 0 => 0,
                    1 => ((i as u64 + 1) << 48) | (draw.next_u64() & 0xff),
                    _ => (draw.next_u64() % (n as u64 * 2)) + 1,
                };
                Candidate {
                    position: i as u32,
                    id: WorkerId(raw),
                    pair_class: (i % 3 + 1) as u32,
                    health: Health {
                        healthy: !draw.next_u64().is_multiple_of(7),
                        overloaded: draw.next_u64().is_multiple_of(5),
                        stalled: draw.next_u64().is_multiple_of(13),
                        ..Health::default()
                    },
                    in_flight: (draw.next_u64() % 20) as u32,
                    ..Candidate::default()
                }
            })
            .collect();

        let tried_len = (draw.next_u64() as usize) % (n.min(80) + 1);
        let excluded_len = (draw.next_u64() as usize) % (n.min(80) + 1);
        let pick_id = |draw: &mut Draw| -> WorkerId {
            if draw.next_u64().is_multiple_of(3) {
                WorkerId(draw.next_u64() % 1000)
            } else {
                candidates[(draw.next_u64() as usize) % n].id
            }
        };
        let tried: Vec<WorkerId> = (0..tried_len).map(|_| pick_id(&mut draw)).collect();
        let excluded: Vec<WorkerId> = (0..excluded_len).map(|_| pick_id(&mut draw)).collect();
        let stalled: Vec<u32> = (0..n as u32)
            .filter(|_| draw.next_u64().is_multiple_of(11))
            .collect();
        let places: Vec<u32> = (0..n as u32)
            .filter(|_| draw.next_u64().is_multiple_of(2))
            .collect();
        let use_places = case % 3 == 0 && !places.is_empty();

        let facts = RequestFacts {
            seed: draw.next_u64(),
            tried: &tried,
            ..RequestFacts::default()
        };
        let cx = Constraints {
            places: use_places.then_some(places.as_slice()),
            stalled: &stalled,
            excluded: &excluded,
            ..Constraints::default()
        };
        let pool_facts = PoolFacts {
            pool_size: n as u32,
            ..PoolFacts::default()
        };

        // Direct `NotTried::retain` matches row-wise `NotTried::keep`.
        let mut kept: Vec<u32> = (0..n as u32).collect();
        NotTried.retain(&facts, &candidates, &cx, &mut kept);
        let expected_kept: Vec<u32> = (0..n as u32)
            .filter(|&i| NotTried.keep(&facts, &candidates[i as usize], &cx))
            .collect();
        assert_eq!(kept, expected_kept, "case {case} retain mismatch");

        // Folded pass and staged pass (`keep-all` disables folding) produce the
        // exact same decision across all randomized inputs and match a direct
        // row-wise reference when healthy unoverloaded workers exist.
        let folded =
            folded_engine
                .engine()
                .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
        let staged = staged_engine.engine().decide(
            &facts,
            &pool_facts,
            &candidates,
            &cx,
            &mut staged_scratch,
        );
        assert_eq!(
            folded.pick().map(|p| (p.targets, p.trace.survivors)),
            staged.pick().map(|p| (p.targets, p.trace.survivors)),
            "case {case} folded vs staged mismatch (n={n}, tried={tried_len}, excluded={excluded_len}, places={use_places})"
        );
        let hard_rows: Vec<u32> = (0..n as u32)
            .filter(|&i| {
                let c = &candidates[i as usize];
                (!use_places || places.contains(&i))
                    && !stalled.contains(&i)
                    && c.health.healthy
                    && !c.health.stalled
                    && !c.health.overloaded
            })
            .collect();
        if !hard_rows.is_empty() {
            let unexcluded: Vec<u32> = hard_rows
                .iter()
                .copied()
                .filter(|&i| NotTried.keep(&facts, &candidates[i as usize], &cx))
                .collect();
            let ref_survivors = if unexcluded.is_empty() {
                &hard_rows
            } else {
                &unexcluded
            };
            let pick = folded.pick().expect("hard rows remain");
            assert_eq!(
                pick.trace.survivors.get(),
                Some(ref_survivors.len() as u32),
                "case {case} survivor count mismatch against row-wise reference"
            );
            let picked_pos = pick.targets.first().expect("a target").position;
            assert!(
                ref_survivors.contains(&picked_pos),
                "case {case} picked position {picked_pos} not in row-wise reference"
            );
        }

        // Pair pass (`keep_side_folded` / `keep_side_held` / unusual paths):
        // folded and staged pair profiles must agree identically.
        let all_decodes: Vec<u32> = (0..n as u32).collect();
        let even_decodes: Vec<u32> = (0..n as u32).filter(|d| d % 2 == 0).collect();
        let partners: Vec<&[u32]> = (0..n)
            .map(|i| {
                if case % 2 == 0 || i % 2 == 0 {
                    all_decodes.as_slice()
                } else {
                    even_decodes.as_slice()
                }
            })
            .collect();
        let classes = PartnerClasses::number(n, partners);
        let prefills: Vec<Candidate> = candidates
            .iter()
            .zip(classes.prefills())
            .map(|(c, &pc)| Candidate {
                pair_class: pc,
                ..*c
            })
            .collect();
        let decodes: Vec<Candidate> = candidates
            .iter()
            .zip(classes.decodes())
            .map(|(c, &dc)| Candidate {
                pair_class: dc,
                ..*c
            })
            .collect();
        let mut pools = PairPools::of(&prefills, &decodes);
        pools.table = classes.table();
        let pair_decision = pair_engine.engine().decide_pair(
            &facts,
            &pool_facts,
            pools,
            &cx,
            &cx,
            &mut pair_scratch,
        );
        let staged_pair = staged_pair_engine.engine().decide_pair(
            &facts,
            &pool_facts,
            pools,
            &cx,
            &cx,
            &mut staged_pair_scratch,
        );
        assert_eq!(
            pair_decision.pick().map(|p| p.targets),
            staged_pair.pick().map(|p| p.targets),
            "case {case} pair folded vs staged mismatch"
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn reentrant_records_with_buffers_decision_fills_each_once() {
    use std::time::Instant;

    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use crate::engine::{
        decide as records_decide,
        records::{DecisionClock, Live, PoolRecords},
    };

    #[derive(Debug)]
    struct ReentrantRecords {
        inner: Arc<AppliedSpec>,
        inner_workers: Arc<[Arc<dyn Worker>]>,
        inner_pool: Arc<PoolRecords>,
        inner_fills: Arc<AtomicUsize>,
    }

    impl Filter for ReentrantRecords {
        fn name(&self) -> &'static str {
            "reentrant-records"
        }

        fn soft(&self) -> bool {
            true
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn retain(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            let clock = DecisionClock::new();
            let live = Live::at(self.inner.engine(), &clock, Instant::now(), None, None);
            let ids = self.inner_pool.ids();
            let inner_tried = [ids[0]];
            let inner_excluded = &ids[1..];
            let mut inner_facts = RequestFacts {
                tried: &inner_tried,
                ..RequestFacts::default()
            };
            let inner_cx = Constraints {
                stalled: &[0],
                excluded: inner_excluded,
                ..Constraints::default()
            };
            let before = id_set_fill_count();
            let decision = records_decide(
                self.inner.engine(),
                &self.inner_pool,
                &self.inner_workers,
                &live,
                &mut inner_facts,
                &inner_cx,
            );
            self.inner_fills
                .store(id_set_fill_count() - before, Ordering::Relaxed);
            let pick = decision.pick().expect("inner records fallback picks");
            assert_eq!(pick.trace.survivors.get(), Some(9));
            let picked_id = pick.targets.first().expect("inner target").id;
            assert_ne!(picked_id, ids[0]);
        }
    }

    let inner_spec = PolicySpec::preset("least_load").expect("preset validates");
    let inner_applied = Arc::new(AppliedSpec::validate(&inner_spec).expect("inner validates"));
    let clock = DecisionClock::new();
    let inner_workers: Arc<[Arc<dyn Worker>]> = (0..10)
        .map(|i| {
            let w = ready_worker(&format!("http://10.0.0.1:{}", 8000 + i), "m");
            w.set_overloaded(true);
            w
        })
        .collect();
    let inner_pool = Arc::new(PoolRecords::new(&inner_workers, &inner_applied, &clock));
    let inner_fills = Arc::new(AtomicUsize::new(usize::MAX));
    let observed = Arc::clone(&inner_fills);

    let mut registry = StageRegistry::builtin();
    registry
        .filter("reentrant-records", move || {
            Box::new(ReentrantRecords {
                inner: Arc::clone(&inner_applied),
                inner_workers: Arc::clone(&inner_workers),
                inner_pool: Arc::clone(&inner_pool),
                inner_fills: Arc::clone(&observed),
            })
        })
        .expect("register host filter");

    let outer_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-tried, reentrant-records, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
"#,
    )
    .expect("outer spec parses");
    let outer = AppliedSpec::validate_in(&outer_spec, &registry, &[]).expect("outer validates");
    let outer_workers: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| ready_worker(&format!("http://10.0.0.2:{}", 9000 + i), "m"))
        .collect();
    let outer_pool = PoolRecords::new(&outer_workers, &outer, &clock);
    let live = Live::at(outer.engine(), &clock, Instant::now(), None, None);
    let tried = &outer_pool.ids()[..5];
    let mut facts = RequestFacts {
        tried,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();

    let before = id_set_fill_count();
    let decision = records_decide(
        outer.engine(),
        &outer_pool,
        &outer_workers,
        &live,
        &mut facts,
        &cx,
    );
    let total_fills = id_set_fill_count() - before;

    assert_eq!(
        inner_fills.load(Ordering::Relaxed),
        1,
        "reentrant records decision must fill its own excluded IdSet once"
    );
    assert_eq!(
        total_fills, 2,
        "outer and inner records decisions must each fill once (got {total_fills})"
    );
    let pick = decision.pick().expect("outer picks untried survivor");
    assert_eq!(pick.trace.survivors.get(), Some(11));
    let picked_id = pick.targets.first().expect("outer target").id;
    assert!(!tried.contains(&picked_id));
}

#[test]
fn in_place_refill_resets_shadow_pair_decode_and_encode_entries() {
    let candidates = pool(12);
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let first_half: Vec<WorkerId> = candidates[..6].iter().map(|c| c.id).collect();
    let second_half: Vec<WorkerId> = candidates[6..12].iter().map(|c| c.id).collect();

    // Single shadow (`shadow_as`): mutating `tried` in place must rebuild and avoid new IDs.
    let single_shadow_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-tried]
    score: [least-load]
    pick: best
  shadow_main:
    filter: [healthy, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
    shadow: shadow_main
"#,
    )
    .expect("single shadow spec parses");
    let single_shadow = AppliedSpec::validate(&single_shadow_spec).expect("validates");
    let mut scratch = Scratch::new();
    let mut tried_buf = first_half.clone();
    let ptr = tried_buf.as_ptr();
    let first = single_shadow
        .engine()
        .shadow(
            &RequestFacts {
                tried: &tried_buf,
                ..RequestFacts::default()
            },
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut scratch,
        )
        .expect("single shadow returns decision");
    assert!(!tried_buf.contains(&first.pick().expect("pick").targets.first().expect("t").id));
    tried_buf.copy_from_slice(&second_half);
    assert_eq!(tried_buf.as_ptr(), ptr);
    let before = id_set_fill_count();
    let second = single_shadow
        .engine()
        .shadow(
            &RequestFacts {
                tried: &tried_buf,
                ..RequestFacts::default()
            },
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut scratch,
        )
        .expect("single shadow returns second decision");
    assert_eq!(id_set_fill_count() - before, 1, "shadow must rebuild IdSet");
    assert!(!tried_buf.contains(&second.pick().expect("pick").targets.first().expect("t").id));

    // Pair (`decide_pair_into`, `decode_again`, `shadow_side_as`, `shadow_decode_later_as`).
    let pair_spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  side:
    filter: [healthy, not-tried]
    score: [least-load]
    pick: best
  shadow_side:
    filter: [healthy, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: side, decode: side }
    shadow: { prefill: shadow_side, decode: shadow_side }
"#,
    )
    .expect("pair spec parses");
    let pair_engine = AppliedSpec::validate(&pair_spec).expect("pair validates");
    let prefills: Vec<Candidate> = candidates
        .iter()
        .map(|c| Candidate {
            pair_class: 1,
            ..*c
        })
        .collect();
    let decodes: Vec<Candidate> = candidates
        .iter()
        .map(|c| Candidate {
            pair_class: 1,
            ..*c
        })
        .collect();
    let pools = PairPools::of(&prefills, &decodes);

    let mut ex_buf = first_half.clone();
    let ex_ptr = ex_buf.as_ptr();
    let mut pair_scratch = Scratch::new();
    let base_facts = RequestFacts::default();
    let first_cx = Constraints {
        excluded: &ex_buf,
        ..Constraints::default()
    };
    let live_first = pair_engine.engine().decide_pair(
        &base_facts,
        &pool_facts,
        pools,
        &first_cx,
        &first_cx,
        &mut pair_scratch,
    );
    let live_first_target = *live_first
        .pick()
        .expect("pair picks")
        .targets
        .first()
        .expect("target");
    assert!(!ex_buf.contains(&live_first_target.id));
    assert!(!ex_buf.contains(&live_first_target.pair.expect("decode").decode_id));

    ex_buf.copy_from_slice(&second_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let second_cx = Constraints {
        excluded: &ex_buf,
        ..Constraints::default()
    };
    let before = id_set_fill_count();
    let live_second = pair_engine.engine().decide_pair(
        &base_facts,
        &pool_facts,
        pools,
        &second_cx,
        &second_cx,
        &mut pair_scratch,
    );
    assert_eq!(
        id_set_fill_count() - before,
        2,
        "decide_pair must rebuild both prefill and decode IdSets"
    );
    let live_second_pick = live_second.pick().expect("second pair picks");
    let live_second_target = *live_second_pick.targets.first().expect("target");
    assert!(!ex_buf.contains(&live_second_target.id));
    assert!(!ex_buf.contains(&live_second_target.pair.expect("decode").decode_id));

    // `shadow_side` on both sides with in-place refilled slice.
    for side in [PairSide::Prefill, PairSide::Decode] {
        ex_buf.copy_from_slice(&first_half);
        assert_eq!(ex_buf.as_ptr(), ex_ptr);
        let cx_a = Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        };
        let a = pair_engine
            .engine()
            .shadow_side(
                0,
                side,
                &base_facts,
                &pool_facts,
                pools,
                &cx_a,
                &cx_a,
                live_second_pick,
                &mut pair_scratch,
                &|_| None,
            )
            .expect("shadow_side returns first decision");
        assert!(!ex_buf.contains(&a.pick().expect("pick").targets.first().expect("t").id));

        ex_buf.copy_from_slice(&second_half);
        assert_eq!(ex_buf.as_ptr(), ex_ptr);
        let cx_b = Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        };
        let before = id_set_fill_count();
        let b = pair_engine
            .engine()
            .shadow_side(
                0,
                side,
                &base_facts,
                &pool_facts,
                pools,
                &cx_b,
                &cx_b,
                live_second_pick,
                &mut pair_scratch,
                &|_| None,
            )
            .expect("shadow_side returns second decision");
        assert_eq!(
            id_set_fill_count() - before,
            1,
            "shadow_side({side:?}) must rebuild IdSet"
        );
        assert!(!ex_buf.contains(&b.pick().expect("pick").targets.first().expect("t").id));
    }

    // `decide_decode` (`decode_again`) and `shadow_decode_later`.
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        ..RequestFacts::default()
    };
    let held_prefill = (prefills[0].id, prefills[0].pair_class);
    ex_buf.copy_from_slice(&first_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let decode_first = pair_engine.engine().decide_decode(
        &decode_facts,
        &pool_facts,
        pools,
        held_prefill,
        None,
        &Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        },
        &mut pair_scratch,
    );
    let decode_first_target = decode_first
        .pick()
        .expect("first decode picks")
        .targets
        .first()
        .expect("t");
    assert_eq!(decode_first_target.id, held_prefill.0);
    assert!(!ex_buf.contains(&decode_first_target.pair.expect("decode").decode_id));
    ex_buf.copy_from_slice(&second_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let before = id_set_fill_count();
    let decode_second = pair_engine.engine().decide_decode(
        &decode_facts,
        &pool_facts,
        pools,
        held_prefill,
        None,
        &Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        },
        &mut pair_scratch,
    );
    assert_eq!(
        id_set_fill_count() - before,
        1,
        "decide_decode must rebuild IdSet"
    );
    let decode_second_target = decode_second
        .pick()
        .expect("decode picks")
        .targets
        .first()
        .expect("t");
    assert_eq!(decode_second_target.id, held_prefill.0);
    assert!(!ex_buf.contains(&decode_second_target.pair.expect("decode").decode_id));

    ex_buf.copy_from_slice(&first_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let _ = pair_engine.engine().shadow_decode_later(
        0,
        &decode_facts,
        &pool_facts,
        pools,
        held_prefill,
        None,
        &Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        },
        &mut pair_scratch,
        &|_| None,
    );
    ex_buf.copy_from_slice(&second_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let before = id_set_fill_count();
    let shadow_later = pair_engine
        .engine()
        .shadow_decode_later(
            0,
            &decode_facts,
            &pool_facts,
            pools,
            held_prefill,
            None,
            &Constraints {
                excluded: &ex_buf,
                ..Constraints::default()
            },
            &mut pair_scratch,
            &|_| None,
        )
        .expect("shadow_decode_later returns decision");
    assert_eq!(
        id_set_fill_count() - before,
        1,
        "shadow_decode_later must rebuild IdSet"
    );
    assert!(!ex_buf.contains(
        &shadow_later
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("t")
            .id
    ));

    // `decide_encode_pair` (`decide_encode_pair_into` encode side).
    let epd_engine = PolicySpec::epd_presets("least_load", "least_load", "least_load")
        .expect("epd spec")
        .validate()
        .expect("epd validates");
    let encoders: Vec<Candidate> = candidates
        .iter()
        .map(|c| Candidate {
            role: Role::Encode,
            has_capacity: true,
            ec_compatible: true,
            vision: true,
            ..*c
        })
        .collect();
    let epd_prefills: Vec<Candidate> = prefills
        .iter()
        .map(|c| Candidate {
            role: Role::Prefill,
            has_capacity: true,
            ec_compatible: true,
            vision: true,
            ..*c
        })
        .collect();
    let epd_decodes: Vec<Candidate> = decodes
        .iter()
        .map(|c| Candidate {
            role: Role::Decode,
            has_capacity: true,
            ec_compatible: true,
            vision: true,
            ..*c
        })
        .collect();
    let epd_pools = PairPools::of(&epd_prefills, &epd_decodes);
    let encoder_facts: Vec<EncoderFacts> = (0..encoders.len())
        .map(|_| EncoderFacts {
            class: 1,
            ..EncoderFacts::default()
        })
        .collect();
    let prefill_classes = vec![1u32; epd_prefills.len()];
    let encode_pool = EncodePool {
        encoders: &encoders,
        facts: &encoder_facts,
        prefill_classes: &prefill_classes,
        ..EncodePool::default()
    };
    let keys = [Identity::hashed(1)];
    let items = EncodeItems {
        keys: &keys,
        one: Some(keys[0]),
        references: Default::default(),
        decode_images: false,
        ring: None,
    };
    let mut epd_facts = RequestFacts::default();
    epd_facts.media.images = 1;
    let mut epd_scratch = Scratch::new();
    let mut placed = EncodePlaced::new();
    let empty_cx = Constraints::default();

    ex_buf.copy_from_slice(&first_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let _ = epd_engine.decide_encode_pair(
        &epd_facts,
        &pool_facts,
        epd_pools,
        encode_pool,
        items,
        &empty_cx,
        &empty_cx,
        &Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        },
        &mut epd_scratch,
        &mut placed,
    );
    assert!(!ex_buf.contains(&placed.encoders().first().expect("encoder").id));

    ex_buf.copy_from_slice(&second_half);
    assert_eq!(ex_buf.as_ptr(), ex_ptr);
    let before = id_set_fill_count();
    let _ = epd_engine.decide_encode_pair(
        &epd_facts,
        &pool_facts,
        epd_pools,
        encode_pool,
        items,
        &empty_cx,
        &empty_cx,
        &Constraints {
            excluded: &ex_buf,
            ..Constraints::default()
        },
        &mut epd_scratch,
        &mut placed,
    );
    assert_eq!(
        id_set_fill_count() - before,
        1,
        "decide_encode_pair must rebuild encode IdSet"
    );
    assert!(!ex_buf.contains(&placed.encoders().first().expect("encoder").id));
}

#[test]
fn lead_miss_reserves_without_filling_table() {
    let spec = PolicySpec::preset("least_load").expect("preset validates");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let mut candidates = pool(8);
    for c in &mut candidates {
        c.health.healthy = false;
    }
    candidates[4].health.healthy = true;
    candidates[7].health.healthy = true;
    let excluded: Vec<WorkerId> = candidates[..5].iter().map(|c| c.id).collect();
    let facts = RequestFacts::default();
    let cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let before = id_set_fill_count();
    let first = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    assert_eq!(
        first
            .pick()
            .expect("row 7 survives")
            .targets
            .first()
            .expect("a target")
            .position,
        7
    );
    assert_eq!(
        id_set_fill_count() - before,
        0,
        "lead miss must reserve without filling the exclusion table"
    );

    candidates[4].health.healthy = false;
    candidates[0].health.healthy = true;
    let before = id_set_fill_count();
    let second = applied
        .engine()
        .decide(&facts, &pool_facts, &candidates, &cx, &mut scratch);
    assert_eq!(
        second
            .pick()
            .expect("row 7 survives")
            .targets
            .first()
            .expect("a target")
            .position,
        7
    );
    assert_eq!(
        id_set_fill_count() - before,
        1,
        "healthy lead row must prepare the exclusion table once"
    );
}

#[test]
fn staged_not_tried_below_threshold_reserves_without_filling_table() {
    #[derive(Debug)]
    struct NarrowOnFirst;

    impl Filter for NarrowOnFirst {
        fn name(&self) -> &'static str {
            "narrow-on-first"
        }

        fn soft(&self) -> bool {
            true
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            facts.seed != 1 || c.position < 8
        }
    }

    let mut stages = StageRegistry::builtin();
    stages
        .filter("narrow-on-first", || Box::new(NarrowOnFirst))
        .expect("a free filter name");
    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, narrow-on-first, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
"#,
    )
    .expect("spec parses");
    let applied = AppliedSpec::validate_in(&spec, &stages, &[]).expect("spec validates");

    let candidates = pool(16);
    let excluded: Vec<WorkerId> = candidates[8..16].iter().map(|c| c.id).collect();
    let cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    let first_facts = RequestFacts {
        seed: 1,
        ..RequestFacts::default()
    };
    let before = id_set_fill_count();
    let first = applied
        .engine()
        .decide(&first_facts, &pool_facts, &candidates, &cx, &mut scratch);
    let first_pick = first.pick().expect("rows 0..8 survive");
    assert!(first_pick.targets.first().expect("a target").position < 8);
    assert_eq!(first_pick.trace.survivors.get(), Some(8));
    assert_eq!(
        id_set_fill_count() - before,
        0,
        "staged not-tried at or below threshold must reserve without filling"
    );

    let second_facts = RequestFacts {
        seed: 2,
        ..RequestFacts::default()
    };
    let before = id_set_fill_count();
    let second =
        applied
            .engine()
            .decide(&second_facts, &pool_facts, &candidates, &cx, &mut scratch);
    let second_pick = second.pick().expect("rows 0..8 survive");
    assert!(second_pick.targets.first().expect("a target").position < 8);
    assert_eq!(second_pick.trace.survivors.get(), Some(8));
    assert_eq!(
        id_set_fill_count() - before,
        1,
        "staged not-tried above threshold must prepare the exclusion table once"
    );
}
