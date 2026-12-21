use super::*;

#[test]
fn a_draw_of_two_reads_no_report_but_the_two_it_draws() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    for seed in 1..=32 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut facts = RequestFacts { seed, ..single() };
        let cx = Constraints::default();
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
        assert_eq!(pool.conversions(), 0, "draw {seed} read all 64 reports");
    }
}

#[test]
fn draw_of_two_never_converts_across_fresh_publications_and_sees_new_loads() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(32);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    for round in 0..3_usize {
        let heavy = round * 10;
        let queued: Vec<i32> = (0..32)
            .map(|at| if at == heavy { 90_000 } else { 0 })
            .collect();
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        for seed in 1..=96_u64 {
            let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
            let mut facts = RequestFacts {
                seed: (round as u64) * 1_000 + seed,
                ..single()
            };
            let cx = Constraints::default();
            let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            let pick = decision.pick().expect("a pick");
            assert_eq!(pick.targets.len(), 2);
            assert_ne!(
                picked(&decision).0 as usize,
                heavy,
                "round {round} seed {seed} picked heavy worker {heavy}"
            );
            assert_eq!(pool.conversions(), 0, "round {round} seed {seed}");
        }
        assert!(held(&pool).is_none());
    }
}

#[test]
fn full_pool_scorers_still_convert_once_per_snapshot_and_pick_accurately() {
    let least_cost: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "default": {
                    "filter": ["healthy", "not-overloaded"],
                    "score": [{"least-cost": {"terms": {"load.waiting_uncached_tokens": 1}, "unreported": "missing-as-zero"}}],
                    "pick": "best"
                }
            }
        }"#,
    )
    .expect("valid least-cost spec");
    for (name, spec) in [
        ("least_load", applied("least_load")),
        ("least_cost", applied_of(least_cost)),
    ] {
        let clock = DecisionClock::new();
        let workers = fleet(16);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let mut at = Instant::now();
        for (snapshot, best) in [(1_u64, 3_usize), (2, 11)] {
            at += Duration::from_millis(1);
            let queued: Vec<i32> = (0..16).map(|i| if i == best { 0 } else { 500 }).collect();
            let (loads, _) = reports(&queued, Duration::from_millis(5));
            for seed in 1..=8_u64 {
                let live = Live::at(spec.engine(), &clock, at, Some(&loads), None);
                let mut facts = RequestFacts { seed, ..single() };
                let cx = Constraints::default();
                let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
                assert_eq!(picked(&decision).0 as usize, best, "{name} snap {snapshot}");
                assert_eq!(pool.conversions(), snapshot, "{name} snap {snapshot}");
            }
        }
    }
}
