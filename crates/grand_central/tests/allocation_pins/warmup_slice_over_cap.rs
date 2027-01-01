use smg_grand_central::{
    document::PolicySpec,
    engine::{AffinityFacts, Constraints, Engine, Phase, Scratch},
};

use super::{allocations_during, facts, fleet, pool};

/// `warmup-slice` is opt-in, so the pin lists it explicitly to reach `fleet_level`.
fn cache_aware_with_warmup_slice() -> Engine {
    let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile")
        .score
        .insert(0, "warmup-slice".into());
    document
        .validate()
        .expect("cache_aware with warmup-slice validates")
}

fn warm_with_one_thin(
    n: u32,
) -> (
    Vec<smg_grand_central::engine::Candidate>,
    Vec<AffinityFacts>,
) {
    let mut view = fleet(n);
    for row in &mut view {
        row.health.healthy = true;
        row.in_flight = 0;
    }
    let mut warm = AffinityFacts::default();
    warm.indexed_blocks = 2_000;
    let mut affinity = vec![warm; n as usize];
    affinity[0].indexed_blocks = 0;
    (view, affinity)
}

#[test]
fn warmup_slice_allocates_nothing_in_steady_state_above_4096_rows_and_alternating_sizes() {
    let engine = cache_aware_with_warmup_slice();
    assert!(
        engine.warm_up_rule_for("m", Phase::Single).is_some(),
        "warmup-slice must be active in the test profile"
    );
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    // Alternating 2,100 and 4,000 rows must not double past a cap and thrash.
    let (view_2100, aff_2100) = warm_with_one_thin(2_100);
    let (view_4000, aff_4000) = warm_with_one_thin(4_000);
    let pool_2100 = pool(2_100);
    let pool_4000 = pool(4_000);
    let mut req_2100 = facts(1);
    req_2100.affinity = &aff_2100;
    let mut req_4000 = facts(2);
    req_4000.affinity = &aff_4000;
    assert!(engine
        .decide(&req_2100, &pool_2100, &view_2100, &cx, &mut scratch)
        .pick()
        .is_some());
    assert!(engine
        .decide(&req_4000, &pool_4000, &view_4000, &cx, &mut scratch)
        .pick()
        .is_some());
    for step in 0..4u64 {
        req_2100.seed = 10 + step * 2;
        req_4000.seed = 11 + step * 2;
        let (d1, a1) = allocations_during(|| {
            engine.decide(&req_2100, &pool_2100, &view_2100, &cx, &mut scratch)
        });
        assert!(d1.pick().is_some());
        assert_eq!(
            a1, 0,
            "alternating 2,100-row decision allocated on step {step}"
        );
        let (d2, a2) = allocations_during(|| {
            engine.decide(&req_4000, &pool_4000, &view_4000, &cx, &mut scratch)
        });
        assert!(d2.pick().is_some());
        assert_eq!(
            a2, 0,
            "alternating 4,000-row decision allocated on step {step}"
        );
    }

    // Pools over 4,096 rows must reuse TLS scratch with zero steady-state allocations.
    let (view_4097, aff_4097) = warm_with_one_thin(4_097);
    let pool_4097 = pool(4_097);
    let mut req_4097 = facts(100);
    req_4097.affinity = &aff_4097;
    assert!(engine
        .decide(&req_4097, &pool_4097, &view_4097, &cx, &mut scratch)
        .pick()
        .is_some());
    for step in 0..4u64 {
        req_4097.seed = 101 + step;
        let (decision, allocations) = allocations_during(|| {
            engine.decide(&req_4097, &pool_4097, &view_4097, &cx, &mut scratch)
        });
        assert!(decision.pick().is_some());
        assert_eq!(
            allocations, 0,
            "4,097-row cache_aware decision with a thin worker allocated on step {step}"
        );
    }
}
