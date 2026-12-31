//! For 26,000 picks over 13 equal rows, 220 is about five standard deviations (mean 2,000, σ ≈ 43).
use super::*;

#[cfg(feature = "in-process")]
mod claims;
mod fewest_sessions;
mod generated_pools;
mod named_rows;
mod refused_rows;
mod rotations;

const REFUSED: [fn(u32) -> bool; 5] = [
    |_| false,
    |i| i % 17 == 5,
    |i| i % 2 == 1,
    |i| i != 6,
    |_| true,
];

#[test]
fn a_draw_hands_out_only_rows_the_whole_pass_keeps() {
    let mut drew = 0u32;
    let mut gave_up = 0u32;
    const NAMES: [&str; 5] = [
        "passthrough",
        "random",
        "round_robin",
        "power_of_two",
        "power_of_two/requests",
    ];
    let mut drew_by = [0u32; NAMES.len()];
    for (which, name) in NAMES.into_iter().enumerate() {
        // Separate engines keep the two round-robin rotations independent.
        let (engine, twin) = (preset(name), preset(name));
        for rows in [8u32, 9, 17, 64, 257] {
            for (fleet, refused) in REFUSED.into_iter().enumerate() {
                let pool = pool_of(rows, refused);
                for seed in 0..40u64 {
                    let tried = [pool[(seed as usize * 7) % pool.len()].id];
                    let facts = RequestFacts {
                        tried: if seed % 3 == 0 { &tried } else { &[] },
                        ..request(seed ^ u64::from(rows) << 32)
                    };
                    let at = format!("{name}, {rows} rows, fleet {fleet}, seed {seed}");
                    match held_against_the_whole_pass(name, &engine, &twin, &facts, &pool, &at) {
                        Held::Drew => {
                            drew += 1;
                            drew_by[which] += 1;
                        }
                        Held::GaveUp => gave_up += 1,
                        Held::ReadWhole | Held::Lifted(_) | Held::Shed => {}
                    }
                }
            }
        }
    }
    assert!(
        drew > 1_000 && gave_up > 100,
        "{drew} drew, {gave_up} gave up"
    );
    assert!(
        drew_by.iter().all(|&drew| drew > 100),
        "{drew_by:?} drew, by picker"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Drew,
    GaveUp,
    ReadWhole,
    Lifted(LiftedVeto),
    Shed,
}

fn held_against_the_whole_pass(
    name: &str,
    engine: &Engine,
    twin: &Engine,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    at: &str,
) -> Held {
    let untried = |c: &&Candidate| !facts.tried.contains(&c.id);
    let ready = || pool.iter().filter(|c| c.health.routable());
    let kept: Vec<u32> = if ready().any(|c| untried(&c)) {
        ready().filter(untried).map(|c| c.position).collect()
    } else {
        ready().map(|c| c.position).collect()
    };
    let got = drawn(engine, facts, pool);
    let want = whole_pass(twin, facts, pool);
    assert_eq!(got.trace().seed, facts.seed, "{at}: the request's seed");
    if kept.is_empty() {
        let Some((veto, tier)) = lifted_tier(pool) else {
            assert!(matches!(got, Decision::Shed(_)), "{at}: {got:?} is no shed");
            assert_eq!(got, want, "{at}: a shed is the whole pass's own");
            return Held::Shed;
        };
        assert_eq!(got.trace().lifted, veto, "{at}: the veto lifted");
        assert_eq!(
            want.trace().lifted,
            veto,
            "{at}: the whole pass's veto lifted"
        );
        let got = positions(&got);
        assert!(
            !got.is_empty() && got.iter().all(|row| tier.contains(row)),
            "{at}: {got:?} holds a row outside the {veto:?} tier {tier:?}"
        );
        return Held::Lifted(veto);
    }
    let pick = got.pick().unwrap_or_else(|| panic!("{at}: a pick"));
    assert_eq!(pick.trace.lifted, LiftedVeto::None, "{at}: a veto lifted");
    let drew = pick.trace.drew_first();
    if !drew {
        assert_eq!(pick.trace.survivors.get(), Some(kept.len() as u32), "{at}");
    }
    let (got, want) = (positions(&got), positions(&want));
    assert!(
        got.iter().all(|row| kept.contains(row)),
        "{at}: {got:?} holds a row a filter refuses (kept {kept:?})"
    );
    let mut once = got.clone();
    once.sort_unstable();
    once.dedup();
    assert_eq!(once.len(), got.len(), "{at}: a row handed out twice");
    assert!(got.len() <= want.len(), "{at}: {got:?} against {want:?}");
    if kept.len() == pool.len() && facts.tried.is_empty() {
        assert_eq!(got.len(), want.len(), "{at}: every target, no row refused");
    }
    if name == "passthrough" {
        assert_eq!(got, want[..got.len()], "{at}: row for row");
    }
    if drew {
        return Held::Drew;
    }
    let every_row_ready: Vec<Candidate> = pool
        .iter()
        .map(|c| Candidate {
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..*c
        })
        .collect();
    // The probe is still a retry, by its number alone, so its tried rows refuse no draw.
    let probe = RequestFacts {
        tried: &[],
        attempt: facts.attempt.max(u8::from(!facts.tried.is_empty())),
        ..*facts
    };
    let asked = drawn(&preset(name), &probe, &every_row_ready);
    if asked.trace().drew_first() {
        Held::GaveUp
    } else {
        Held::ReadWhole
    }
}

fn lifted_tier(pool: &[Candidate]) -> Option<(LiftedVeto, Vec<u32>)> {
    let rows = |keeps: fn(Health) -> bool| -> Vec<u32> {
        pool.iter()
            .filter(|c| keeps(c.health))
            .map(|c| c.position)
            .collect()
    };
    let busy = rows(Health::routable_ignoring_overload);
    if !busy.is_empty() {
        return Some((LiftedVeto::Overload, busy));
    }
    let doubted = rows(|h| h.healthy && !h.breaker_open && !h.draining);
    (!doubted.is_empty()).then_some((LiftedVeto::Liveness, doubted))
}

#[test]
fn a_decision_gave_up_a_draw_only_where_one_was_asked() {
    let ready = |_| Health {
        healthy: true,
        ..Health::default()
    };
    let only_row_6 = |row| Health {
        healthy: row == 6,
        ..Health::default()
    };
    let none_ready = |_| Health::default();
    let overloaded = |_| Health {
        healthy: true,
        overloaded: true,
        ..Health::default()
    };
    let stalled = |_| Health {
        healthy: true,
        stalled: true,
        ..Health::default()
    };
    let row_6_live = |row| Health {
        healthy: true,
        overloaded: true,
        stalled: row != 6,
        ..Health::default()
    };
    type Fleet = fn(u32) -> Health;
    type Case = (&'static str, u32, Fleet, &'static [u32], u64, Held);
    let draw_from = DRAW_FROM as u32;
    let cases: [Case; 13] = [
        ("random", draw_from - 1, ready, &[], 3, Held::ReadWhole),
        ("random", draw_from, ready, &[], 3, Held::Drew),
        (
            "power_of_two",
            draw_from - 1,
            ready,
            &[],
            3,
            Held::ReadWhole,
        ),
        ("power_of_two", draw_from, ready, &[], 3, Held::Drew),
        ("round_robin", draw_from, ready, &[0], 3, Held::ReadWhole),
        // Every draw of this seed lands on a tried row.
        ("random", draw_from, ready, &[2, 4, 6], 1819, Held::GaveUp),
        ("random", draw_from - 1, only_row_6, &[], 3, Held::ReadWhole),
        ("random", draw_from, only_row_6, &[], 3, Held::GaveUp),
        (
            "random",
            draw_from,
            overloaded,
            &[],
            3,
            Held::Lifted(LiftedVeto::Overload),
        ),
        (
            "random",
            draw_from,
            row_6_live,
            &[],
            3,
            Held::Lifted(LiftedVeto::Overload),
        ),
        (
            "random",
            draw_from,
            stalled,
            &[],
            3,
            Held::Lifted(LiftedVeto::Liveness),
        ),
        ("random", draw_from, none_ready, &[], 3, Held::Shed),
        ("power_of_two", draw_from, none_ready, &[0], 3, Held::Shed),
    ];
    for (name, rows, health, tried, seed, want) in cases {
        let pool: Vec<Candidate> = (0..rows)
            .map(|row| Candidate {
                health: health(row),
                ..candidate(row, row % 5)
            })
            .collect();
        let tried: Vec<WorkerId> = tried.iter().map(|&row| pool[row as usize].id).collect();
        let facts = RequestFacts {
            tried: &tried,
            ..request(seed)
        };
        let at = format!("{name}, {rows} rows, tried {tried:?}, seed {seed}");
        let (engine, twin) = (preset(name), preset(name));
        let held = held_against_the_whole_pass(name, &engine, &twin, &facts, &pool, &at);
        assert_eq!(held, want, "{at}");
    }
}

#[test]
fn a_pool_under_the_draws_size_is_read_whole() {
    for name in ["passthrough", "random", "round_robin", "power_of_two"] {
        let engine = preset(name);
        let facts = request(3);
        let under = pool_of(DRAW_FROM as u32 - 1, |_| false);
        let trace = *drawn(&engine, &facts, &under).trace();
        assert!(!trace.drew_first(), "{name}");
        assert_eq!(trace.survivors.get(), Some(DRAW_FROM as u32 - 1), "{name}");
        let at = pool_of(DRAW_FROM as u32, |_| false);
        let trace = *drawn(&engine, &facts, &at).trace();
        assert!(trace.drew_first(), "{name}");
        assert_eq!(
            trace.survivors.get(),
            None,
            "{name}: a draw counts no survivor"
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_pick_of_two_draws_over_a_small_pool_before_its_records_are_written() {
    const PAIRS: [&str; 2] = ["power_of_two", "power_of_two/requests"];
    let (shared, cx) = (PoolFacts::default(), Constraints::default());
    let sizes = [
        WRITTEN_PAIR_FROM - 1,
        WRITTEN_PAIR_FROM,
        DRAW_FROM - 1,
        DRAW_FROM,
    ];
    for name in ["passthrough", "random", "round_robin"]
        .into_iter()
        .chain(PAIRS)
    {
        let from = if PAIRS.contains(&name) {
            WRITTEN_PAIR_FROM
        } else {
            DRAW_FROM
        };
        let engine = preset(name);
        for rows in sizes {
            let asked = engine.drawn_for(&request(3), &shared, rows).is_some();
            assert_eq!(asked, rows >= from, "{name} over {rows} rows");
        }
    }
    let (mut same, mut gave_up) = (0u32, 0u32);
    for name in PAIRS {
        let engine = preset(name);
        let both = |facts: &RequestFacts<'_>, pool: &[Candidate]| {
            let want = drawn(&engine, facts, pool);
            let draw = engine.drawn_for(facts, &shared, pool.len());
            let mut written = 0u32;
            let mut write = |fixed: &Candidate, row: &mut Candidate| {
                written += 1;
                *row = *fixed;
            };
            let mut buffer = vec![Candidate::default(); pool.len()];
            let got = engine.decide_drawn::<false>(
                draw.expect("a pair's draw"),
                facts,
                &shared,
                pool,
                &mut buffer,
                &mut write,
                &cx,
                &mut Scratch::new(),
            );
            (got, want, written)
        };
        for rows in WRITTEN_PAIR_FROM..DRAW_FROM {
            for (fleet, refused) in REFUSED.into_iter().enumerate() {
                let pool = pool_of(rows as u32, refused);
                let mut loaded = pool.clone();
                for row in &mut loaded {
                    row.in_flight = row.position;
                }
                for seed in 0..64u64 {
                    let facts = request(seed ^ (rows as u64) << 32);
                    let at = format!("{name}, {rows} rows, fleet {fleet}, seed {seed}");
                    let (got, want, written) = both(&facts, &pool);
                    let kept = pool.iter().filter(|c| c.health.healthy).count();
                    if kept < 2 {
                        assert_eq!(positions(&got), positions(&want), "{at}: the pass's own");
                        assert_eq!(got.pick().is_some(), kept == 1, "{at}");
                        continue;
                    }
                    let (got_rows, want_rows) = (positions(&got), positions(&want));
                    assert_eq!(got_rows.len(), 2, "{at}: the pick and its alternate");
                    assert_eq!(want_rows.len(), 2, "{at}: the pass hands out two");
                    assert_ne!(got_rows[0], got_rows[1], "{at}: a row handed out twice");
                    assert!(
                        got_rows.iter().all(|&row| !refused(row)),
                        "{at}: {got_rows:?} holds a row a filter refuses"
                    );
                    if fleet != 0 {
                        // The fallback pass and a successful draw's tie break must both
                        // start from the original seed here.
                        if got.trace().survivors.get().is_none() {
                            assert_eq!(written, 2, "{at}: two records of {rows}");
                        } else {
                            assert_eq!(got_rows, want_rows, "{at}: the pass's own pick");
                            gave_up += 1;
                        }
                        continue;
                    }
                    assert_eq!(written, 2, "{at}: two records of {rows}");
                    assert_eq!(got.trace().survivors.get(), None, "{at}: no count");
                    let counted = want.trace().survivors.get();
                    assert_eq!(counted, Some(rows as u32), "{at}: the pass counts");
                    assert_eq!(got_rows, want_rows, "{at}: the pass's two rows");
                    let (got, want, _) = both(&facts, &loaded);
                    assert_eq!(positions(&got), positions(&want), "{at}: the pass's order");
                    same += 1;
                }
            }
        }
    }
    let sizes = (DRAW_FROM - WRITTEN_PAIR_FROM) as u32;
    assert_eq!(same, 2 * sizes * 64, "the decisions over a ready pool");
    assert!(gave_up > 0, "no draw gave up at a refused row");
}

#[test]
fn a_profile_with_a_stage_that_is_not_row_wise_never_draws() {
    #[derive(Debug)]
    struct Whole;
    impl Filter for Whole {
        fn name(&self) -> &'static str {
            "whole"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }
    let engine = Engine::new(
        vec![Profile {
            name: "two".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(Handed(Arc::default())),
                weight: 1.0,
            }],
            picker: Box::new(PowerOfTwo),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    let pool = pool_of(64, |_| false);
    let trace = *drawn(&engine, &request(1), &pool).trace();
    assert!(!trace.drew_first());
    assert_eq!(trace.survivors.get(), Some(64));
    let trace = *drawn(&preset("least_load"), &request(1), &pool).trace();
    assert!(!trace.drew_first());
    let engine = Engine::new(
        vec![Profile {
            name: "whole".into(),
            filters: vec![Box::new(Healthy), Box::new(Whole)],
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    let pool = pool_of(DRAW_FROM as u32, |_| false);
    let trace = *drawn(&engine, &request(1), &pool).trace();
    assert!(!trace.drew_first());
    assert_eq!(trace.survivors.get(), Some(DRAW_FROM as u32));
}

fn two_by_requests() -> Engine {
    let profile = Profile {
        name: "two".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(LeastRequests),
            weight: 1.0,
        }],
        picker: Box::new(PowerOfTwo),
    };
    Engine::new(vec![profile], vec![single_binding()], 1, Needs::default())
}

#[test]
fn a_pick_of_two_over_least_requests_draws_the_whole_passs_two_rows() {
    let engine = two_by_requests();
    assert!(draws_first(&engine.profiles[0]));
    let mut tied = 0u32;
    for rows in [DRAW_FROM as u32, 64, 512] {
        let counted = |refused: fn(u32) -> bool| -> Vec<Candidate> {
            pool_of(rows, refused)
                .into_iter()
                .map(|row| Candidate {
                    in_flight: row.position / 2,
                    ..row
                })
                .collect()
        };
        let pool = counted(|_| false);
        let thinned = counted(|i| i % 17 == 5);
        for seed in 0..64u64 {
            let facts = request(seed ^ u64::from(rows) << 32);
            let at = format!("{rows} rows, seed {seed}");
            let got = drawn(&engine, &facts, &pool);
            let want = whole_pass(&engine, &facts, &pool);
            assert!(got.trace().drew_first(), "{at}: the decision drew");
            assert_eq!(got.trace().survivors.get(), None, "{at}: no count");
            assert_eq!(want.trace().survivors.get(), Some(rows), "{at}");
            let (got, mut want) = (positions(&got), positions(&want));
            assert_eq!(got.len(), 2, "{at}: the pick and its alternate");
            if got[0] / 2 == got[1] / 2 {
                tied += 1;
                want.sort_unstable_by_key(|row| *row != got[0]);
            } else {
                assert!(got[0] / 2 < got[1] / 2, "{at}: the fewer in flight leads");
            }
            assert_eq!(got, want, "{at}: the pass's two rows");
            let got = positions(&drawn(&engine, &facts, &thinned));
            assert_eq!(got.len(), 2, "{at}: two rows behind refused ones");
            assert!(got.iter().all(|row| row % 17 != 5), "{at}: {got:?}");
        }
    }
    assert!(tied > 0, "no two drawn rows tied");
}

#[test]
fn a_pick_of_two_over_least_requests_is_uniform_behind_refused_rows_on_both_roads() {
    type Road = fn(&Engine, &RequestFacts<'_>, &[Candidate]) -> Decision;
    const DECISIONS: u32 = 26_000;
    let engine = two_by_requests();
    let pool: Vec<Candidate> = pool_of(16, |i| [3, 7, 11].contains(&i))
        .into_iter()
        .map(|c| Candidate { in_flight: 0, ..c })
        .collect();
    let roads: [(&str, bool, Road); 2] = [
        ("the draw", true, drawn),
        ("the whole pass", false, whole_pass),
    ];
    for (road, draws, decide) in roads {
        let mut first = [0u32; 16];
        for seed in 0..u64::from(DECISIONS) {
            let decision = decide(&engine, &request(seed), &pool);
            assert_eq!(decision.trace().drew_first(), draws, "{road}");
            first[positions(&decision)[0] as usize] += 1;
        }
        for row in 0..16usize {
            if [3, 7, 11].contains(&row) {
                assert_eq!(first[row], 0, "{road}: a refused row handed out");
            } else {
                assert!(
                    first[row].abs_diff(DECISIONS / 13) < 220,
                    "{road}: {first:?}"
                );
            }
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_small_pools_pick_of_two_over_least_requests_ends_its_draw_at_a_refused_row() {
    let engine = two_by_requests();
    let (shared, cx) = (PoolFacts::default(), Constraints::default());
    let (mut stood, mut gave_up) = (0u32, 0u32);
    for rows in WRITTEN_PAIR_FROM..DRAW_FROM {
        let pool: Vec<Candidate> = pool_of(rows as u32, |i| i % 5 == 2)
            .into_iter()
            .map(|row| Candidate {
                in_flight: row.position,
                ..row
            })
            .collect();
        for seed in 0..64u64 {
            let facts = request(seed ^ (rows as u64) << 32);
            let at = format!("{rows} rows, seed {seed}");
            let want = drawn(&engine, &facts, &pool);
            let draw = engine.drawn_for(&facts, &shared, pool.len());
            let mut written = 0u32;
            let mut write = |fixed: &Candidate, row: &mut Candidate| {
                written += 1;
                *row = *fixed;
            };
            let mut buffer = vec![Candidate::default(); pool.len()];
            let got = engine.decide_drawn::<false>(
                draw.expect("a draw of two"),
                &facts,
                &shared,
                &pool,
                &mut buffer,
                &mut write,
                &cx,
                &mut Scratch::new(),
            );
            let got_rows = positions(&got);
            assert!(
                got_rows.iter().all(|row| row % 5 != 2),
                "{at}: {got_rows:?}"
            );
            if got.trace().survivors.get().is_none() {
                assert_eq!(written, 2, "{at}: two records of {rows}");
                stood += 1;
            } else {
                assert_eq!(got_rows, positions(&want), "{at}: the pass's own pick");
                gave_up += 1;
            }
        }
    }
    assert!(stood > 0 && gave_up > 0, "{stood} stood, {gave_up} gave up");
}

#[test]
fn a_picker_that_reads_no_score_draws_beside_least_requests_as_the_pass_picks() {
    let beside = |picker: Box<dyn Picker>| {
        let profile = Profile {
            name: "beside".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker,
        };
        assert!(draws_first(&profile));
        Engine::new(vec![profile], vec![single_binding()], 1, Needs::default())
    };
    for rows in [DRAW_FROM as u32, 64] {
        let pool = pool_of(rows, |_| false);
        let seeded = [
            ("passthrough", beside(Box::new(Passthrough))),
            ("random", beside(Box::new(Random))),
        ];
        for (name, engine) in seeded {
            for seed in 0..64u64 {
                let facts = request(seed ^ u64::from(rows) << 32);
                let at = format!("{name}, {rows} rows, seed {seed}");
                let got = drawn(&engine, &facts, &pool);
                assert!(got.trace().drew_first(), "{at}: the decision drew");
                let want = whole_pass(&engine, &facts, &pool);
                assert_eq!(positions(&got), positions(&want), "{at}: row for row");
            }
        }
        type Road = fn(&Engine, &RequestFacts<'_>, &[Candidate]) -> Decision;
        let roads: [(&str, Road); 2] = [("the draw", drawn), ("the whole pass", whole_pass)];
        for (road, decide) in roads {
            let engine = beside(Box::<RoundRobin>::default());
            let mut led = vec![0u32; rows as usize];
            for turn in 0..u64::from(rows) {
                let decision = decide(&engine, &request(turn), &pool);
                led[positions(&decision)[0] as usize] += 1;
            }
            assert!(led.iter().all(|&turns| turns == 1), "{road}: {led:?}");
        }
    }
}

#[test]
fn every_preset_draws_first_or_not_as_listed() {
    const DRAWS: [(&str, bool); 11] = [
        ("round_robin", true),
        ("random", true),
        ("passthrough", true),
        ("power_of_two", true),
        ("power_of_two/requests", true),
        ("least_load", false),
        ("bucket", false),
        ("cache_aware", true),
        ("prefix_hash", false),
        ("consistent_hashing", false),
        ("manual", false),
    ];
    let said: Vec<(&str, bool)> = DRAWS
        .into_iter()
        .map(|(name, _)| {
            let engine = preset(name);
            (
                name,
                engine.profiles.iter().all(|profile| draws_first(profile)),
            )
        })
        .collect();
    assert_eq!(said, DRAWS);
}

#[test]
fn a_sampled_best_draws_under_the_least_requests_stage() {
    let engine = Engine::new(
        vec![Profile {
            name: "sampled".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(pickers::SampledBest::new(4)),
        }],
        vec![Binding {
            model: "m".into(),
            profile: 0,
            ..single_binding()
        }],
        1,
        Needs::default(),
    );
    let pool: Vec<Candidate> = pool_of(64, |_| false)
        .into_iter()
        .map(|row| Candidate {
            in_flight: 64 - row.position,
            ..row
        })
        .collect();
    let holders = [holding(20, 8)];
    let mut led = 0;
    for seed in 0..64u64 {
        let facts = naming(seed, &holders);
        let got = drawn(&engine, &facts, &pool);
        assert!(got.trace().drew_first(), "seed {seed}: the decision drew");
        let handed = positions(&got);
        assert_eq!(
            handed.first(),
            handed.iter().max(),
            "seed {seed}: the furthest of the rows handed leads"
        );
        led += u32::from(handed.first() == Some(&63));
        let whole = whole_pass(&engine, &facts, &pool);
        assert_eq!(positions(&whole).first(), Some(&63), "seed {seed}");
    }
    assert!(
        led < 32,
        "the pool's least row led {led} of 64 decisions over a sample of four"
    );
    let unnamed = drawn(&engine, &request(1), &pool);
    assert!(
        unnamed.trace().drew_first(),
        "no affinity stage: draws without named rows"
    );
    let handed = positions(&unnamed);
    assert_eq!(handed.first(), handed.iter().max());
}

#[test]
fn the_drawing_pickers_keep_their_law_over_the_rows_the_pass_keeps() {
    let pool: Vec<Candidate> = pool_of(16, |i| [3, 7, 11].contains(&i))
        .into_iter()
        .map(|c| Candidate { in_flight: 0, ..c })
        .collect();
    const DECISIONS: u32 = 26_000;
    for name in ["random", "power_of_two"] {
        let engine = preset(name);
        let mut scratch = Scratch::new();
        let mut first = [0u32; 16];
        let mut any = [0u32; 16];
        for seed in 0..u64::from(DECISIONS) {
            let decision = engine.decide(
                &request(seed),
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut scratch,
            );
            let rows = positions(&decision);
            first[rows[0] as usize] += 1;
            for row in rows {
                any[row as usize] += 1;
            }
        }
        for row in 0..16usize {
            if [3, 7, 11].contains(&row) {
                assert_eq!(any[row], 0, "{name}: a refused row handed out");
            } else {
                assert!(
                    first[row].abs_diff(DECISIONS / 13) < 220,
                    "{name}: {first:?}"
                );
            }
        }
        let (low, high) = (any.iter().filter(|n| **n > 0).min(), any.iter().max());
        let (low, high) = (*low.expect("a row"), *high.expect("a row"));
        assert!(
            high - low < high / 10,
            "{name}: every target, by row: {any:?}"
        );
    }
}

#[test]
fn an_encode_item_never_draws() {
    let engine = PolicySpec::epd_presets("passthrough", "least_load", "least_load")
        .expect("the presets")
        .validate()
        .expect("the spec validates");
    let pool: Vec<Candidate> = (0..16).map(|i| encode_candidate(i, i != 0, true)).collect();
    let decision = drawn(&engine, &encode_facts(0), &pool);
    assert_eq!(positions(&decision), [1, 2, 3, 4]);
    assert!(!decision.trace().drew_first());
    assert_eq!(decision.trace().survivors.get(), Some(15));
}

#[test]
fn a_drawn_decision_replays_from_its_seed_and_a_widened_one_too() {
    for name in ["random", "power_of_two"] {
        let engine = preset(name);
        for (fleet, refused) in REFUSED.into_iter().enumerate() {
            let pool = pool_of(64, refused);
            for seed in 0..200 {
                let facts = request(seed);
                let first = drawn(&engine, &facts, &pool);
                assert_eq!(
                    first,
                    drawn(&engine, &facts, &pool),
                    "{name}, fleet {fleet}"
                );
            }
        }
    }
}

fn holding(row: u32, overlap_blocks: u32) -> crate::engine::AffinityHolder {
    crate::engine::AffinityHolder {
        row,
        overlap_blocks,
        predicted_blocks: 0,
    }
}

fn naming(seed: u64, holders: &[crate::engine::AffinityHolder]) -> RequestFacts<'_> {
    static HASHES: [u64; 16] = [0; 16];
    RequestFacts {
        block_hashes: &HASHES,
        prompt_tokens: 256,
        named: Some(AffinityRows {
            holders,
            ..AffinityRows::default()
        }),
        ..request(seed)
    }
}

fn two_samples() -> Engine {
    let bound = |model: &str, profile| Binding {
        model: model.into(),
        profile,
        ..single_binding()
    };
    sampled_under(vec![bound("narrow", 0), bound("wide", 1)])
}

fn sampled_under(bindings: Vec<Binding>) -> Engine {
    let sampled = |name: &str, sample| Profile {
        name: name.into(),
        filters: vec![Box::new(Healthy)],
        scorers: Vec::new(),
        picker: Box::new(pickers::SampledBest::new(sample)),
    };
    Engine::new(
        vec![sampled("narrow", 4), sampled("wide", 16)],
        bindings,
        1,
        Needs::default(),
    )
}

#[derive(Debug)]
struct Weighs {
    every: bool,
    handed: Arc<Mutex<Vec<u32>>>,
}

impl Lifecycle for Weighs {}

impl Scorer for Weighs {
    fn name(&self) -> &'static str {
        "weighs"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        *self.handed.lock().expect("the probe's rows") = kept.to_vec();
        for (o, &row) in out.iter_mut().zip(kept) {
            let holds = facts.affinity_at(row).overlap_blocks > 0;
            *o = if holds { 1.0 } else { 0.5 };
        }
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn weighs_every_holder(&self) -> bool {
        self.every
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: true,
            ..Needs::default()
        }
    }
}

fn weighing(
    every: bool,
    filter: Box<dyn Filter>,
    picker: Box<dyn Picker>,
) -> (Engine, Arc<Mutex<Vec<u32>>>) {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let scorer = Weighs {
        every,
        handed: Arc::clone(&handed),
    };
    let profile = Profile {
        name: "weighing".into(),
        filters: vec![filter],
        scorers: vec![WeightedScorer {
            scorer: Box::new(scorer),
            weight: 1.0,
        }],
        picker,
    };
    let engine = Engine::new(vec![profile], vec![single_binding()], 1, Needs::default());
    (engine, handed)
}

#[test]
fn a_scorer_that_weighs_every_holder_is_handed_each_one_on_either_road() {
    let sampled = || -> Box<dyn Picker> { Box::new(pickers::SampledBest::new(4)) };
    let (capped, _) = weighing(false, Box::new(Healthy), sampled());
    assert_eq!(capped.sample_for("m", Phase::Single), 4);
    assert_eq!(capped.affinity_rows_cap("m", Phase::Single), 4);

    let (engine, handed) = weighing(true, Box::new(Healthy), sampled());
    assert_eq!(engine.sample_for("m", Phase::Single), 4);
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    assert_eq!(engine.marks[0].ahead(), Marks::EVERY_HOLDER);
    assert_eq!(capped.marks[0].ahead(), Marks::DRAWS_FIRST | Marks::JOINED);
    let pool = pool_of(64, |_| false);
    let holders: Vec<crate::engine::AffinityHolder> =
        (40..45).map(|row| holding(row, 12)).collect();
    let warming = [1, 2, 3, 4, 5];
    for seed in 0..40 {
        let got = drawn(&engine, &naming(seed, &holders[..4]), &pool);
        assert!(got.trace().drew_first(), "seed {seed}: the sample stands");
        let rows = handed.lock().expect("the probe's rows").clone();
        let joined = rows.iter().filter(|row| (40..44).contains(*row)).count();
        assert_eq!(joined, 4, "seed {seed}: each holder once, in {rows:?}");
        assert!(rows.len() <= 4 + 4, "seed {seed}: {rows:?}");
        assert!(lead(&got).is_some_and(|row| (40..44).contains(&row)));
        let past = [
            naming(seed, &holders),
            RequestFacts {
                named: Some(AffinityRows {
                    holders: &holders[..2],
                    warming: &warming,
                    ..AffinityRows::default()
                }),
                ..naming(seed, &[])
            },
        ];
        for facts in &past {
            let got = drawn(&engine, facts, &pool);
            assert!(!got.trace().drew_first(), "seed {seed}: past the sample");
            let rows = handed.lock().expect("the probe's rows").len();
            assert_eq!(rows, 64, "seed {seed}: every row is handed");
            assert!(lead(&got).is_some_and(|row| (40..45).contains(&row)));
        }
    }
}

#[test]
fn the_cap_of_the_rows_named_is_said_in_one_order() {
    #[derive(Debug)]
    struct Shown;

    impl Lifecycle for Shown {}

    impl DecisionScope for Shown {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

        fn close(&self) {}
    }

    impl Filter for Shown {
        fn name(&self) -> &'static str {
            "shown"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    let sampled = || -> Box<dyn Picker> { Box::new(pickers::SampledBest::new(4)) };
    let read = |engine: &Engine| {
        let sample = engine.sample_for("m", Phase::Single);
        (sample, engine.affinity_rows_cap("m", Phase::Single))
    };
    for every in [false, true] {
        let (shown, _) = weighing(every, Box::new(Shown), sampled());
        assert_eq!(read(&shown), (0, 0), "shown to a plugin, the word {every}");
        let (whole, _) = weighing(every, Box::new(Healthy), Box::new(Best));
        assert_eq!(read(&whole), (0, u32::MAX), "no sample, the word {every}");
    }
    let (weighed, _) = weighing(true, Box::new(Healthy), sampled());
    assert_eq!(read(&weighed), (4, u32::MAX));
    let (capped, _) = weighing(false, Box::new(Healthy), sampled());
    assert_eq!(read(&capped), (4, 4));
}

#[test]
fn a_scorer_that_weighs_every_holder_draws_under_no_picker_the_rows_named_do_not_join() {
    let pool = pool_of(64, |_| false);
    let holders: Vec<crate::engine::AffinityHolder> =
        (40..60).map(|row| holding(row, 12)).collect();
    for every in [false, true] {
        let (engine, handed) = weighing(every, Box::new(Healthy), Box::new(Random));
        assert_eq!(engine.sample_for("m", Phase::Single), 0);
        assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
        for named in [&holders[..], &[]] {
            for seed in 0..40 {
                let got = drawn(&engine, &naming(seed, named), &pool);
                let said = format!("{} named, seed {seed}", named.len());
                assert_eq!(got.trace().drew_first(), !every, "{said}");
                let rows = handed.lock().expect("the probe's rows").len();
                assert_eq!(rows, if every { 64 } else { 4 }, "{said}");
            }
        }
    }
}

#[test]
fn under_a_temperature_a_sampled_decision_weighs_every_holder_on_either_road() {
    use crate::document::spec::{ScoreSpec, ScoreStage};

    const SEEDS: u64 = 10_000;
    let cache_aware = |temperature: Option<f32>| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        let profile = document.profiles.get_mut("cache_aware");
        for stage in &mut profile.expect("the preset's profile").score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                prefix.temperature = temperature;
            }
        }
        document.validate().expect("the document validates")
    };
    let engine = cache_aware(Some(1.0));
    assert_eq!(engine.sample_for("m", Phase::Single), 16);
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    let pool = pool_of(64, |_| false);
    let holders: Vec<crate::engine::AffinityHolder> = (0..17)
        .map(|row| holding(row, if row < 8 { 8 } else { 4 }))
        .collect();
    let shallow = |holders: &[crate::engine::AffinityHolder], draws: bool| {
        let mut led = 0u64;
        for seed in 0..SEEDS {
            let got = drawn(&engine, &naming(seed, holders), &pool);
            assert_eq!(got.trace().drew_first(), draws, "seed {seed}");
            let lead = lead(&got).expect("a pick");
            assert!((lead as usize) < holders.len(), "seed {seed}: row {lead}");
            led += u64::from(lead >= 8);
        }
        led as f64 / SEEDS as f64
    };
    let within = shallow(&holders[..16], true);
    assert!((within - 0.269).abs() < 0.02, "{within}");
    let past = shallow(&holders, false);
    assert!((past - 0.293).abs() < 0.02, "{past}");
    #[cfg(feature = "in-process")]
    {
        let unwritten = PoolFacts::default();
        let within = naming(1, &holders[..16]);
        assert!(engine.drawn_for(&within, &unwritten, 64).is_some());
        assert!(engine
            .drawn_for(&naming(1, &holders), &unwritten, 64)
            .is_none());
        let plain = cache_aware(None);
        assert!(plain.drawn_for(&within, &unwritten, 64).is_some());
    }
}

#[test]
fn under_an_accounting_time_a_sampled_decision_leads_as_the_whole_pass_does() {
    use crate::document::spec::{ScoreSpec, ScoreStage};

    let cache_aware = |time: Option<u64>| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        let profile = document.profiles.get_mut("cache_aware");
        for stage in &mut profile.expect("the preset's profile").score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                prefix.accounting_ttl_ms = time;
            }
        }
        document.validate().expect("the document validates")
    };
    let recorded = crate::engine::AffinityHolder {
        row: 40,
        overlap_blocks: 0,
        predicted_blocks: 3,
    };
    let few = [holding(20, 2), holding(30, 1), recorded];
    let many: Vec<crate::engine::AffinityHolder> = (0..16)
        .map(|row| holding(row, 1 + row % 2))
        .chain([recorded])
        .collect();
    let pool = pool_of(64, |_| false);
    for (time, leads) in [(Some(200), 40), (None, 20)] {
        let engine = cache_aware(time);
        assert_eq!(engine.sample_for("m", Phase::Single), 16, "{time:?}");
        let cap = if time.is_some() { u32::MAX } else { 16 };
        assert_eq!(engine.affinity_rows_cap("m", Phase::Single), cap);
        for seed in 0..200 {
            let within = naming(seed, &few);
            let got = drawn(&engine, &within, &pool);
            assert!(got.trace().drew_first(), "{time:?}, seed {seed}");
            assert_eq!(lead(&got), Some(leads), "{time:?}, seed {seed}");
            let whole = whole_pass(&engine, &within, &pool);
            assert_eq!(lead(&whole), Some(leads), "{time:?}, seed {seed}");
            if time.is_some() {
                let got = drawn(&engine, &naming(seed, &many), &pool);
                assert!(!got.trace().drew_first(), "seed {seed}: read whole");
                assert_eq!(lead(&got), Some(40), "seed {seed}: read whole");
            }
        }
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "beside an empty column and no mean in flight")]
fn a_mean_in_flight_a_host_wrote_stops_a_debug_build() {
    let engine = preset("cache_aware");
    let holders = [holding(3, 12)];
    let facts = RequestFacts {
        named: Some(AffinityRows {
            holders: &holders,
            mean_in_flight: Some(2.0),
            ..AffinityRows::default()
        }),
        ..request(1)
    };
    let decision = drawn(&engine, &facts, &pool_of(8, |_| false));
    panic!("a mean the host wrote answered {decision:?}");
}

#[test]
fn a_sampled_draw_stands_under_a_filter_that_refuses_half_of_the_pool() {
    let engine = preset("cache_aware");
    let holders = [holding(5, 12)];
    let pool = pool_of(64, |i| i % 2 == 0);
    for seed in 0..500u64 {
        let got = drawn(&engine, &naming(seed, &holders), &pool);
        assert!(got.trace().drew_first(), "seed {seed}");
        let rows = positions(&got);
        assert!(rows.iter().all(|row| row % 2 == 1), "seed {seed}: {rows:?}");
    }
    let got = drawn(&engine, &naming(1, &holders), &pool_of(64, |_| true));
    assert!(!got.trace().drew_first());
    assert!(got.pick().is_none());
}

fn best_bits<const K: usize>(
    read: impl Fn(&[f32], &mut [(usize, f32); K]) -> usize,
    scores: &[f32],
) -> ([(usize, u32); K], usize) {
    let mut top = [(usize::MAX, f32::NEG_INFINITY); K];
    let len = read(scores, &mut top);
    (top.map(|(i, score)| (i, score.to_bits())), len)
}

/// For a full list the rejection test uses `<=`, but insertion uses `>`. NaN satisfies neither.
fn a_row_at_a_time<const K: usize>(scores: &[f32], top: &mut [(usize, f32); K]) -> usize {
    let mut kept: Vec<(usize, f32)> = Vec::with_capacity(K);
    for (i, &score) in scores.iter().enumerate() {
        if kept.len() == K {
            if score <= kept[K - 1].1 {
                continue;
            }
            kept.pop();
        }
        let mut at = kept.len();
        while at > 0 && score > kept[at - 1].1 {
            at -= 1;
        }
        kept.insert(at, (i, score));
    }
    top[..kept.len()].copy_from_slice(&kept);
    kept.len()
}

#[test]
fn the_pass_keeps_the_rows_a_read_of_one_row_at_a_time_keeps() {
    fn held<const K: usize>(scores: &[f32]) {
        assert_eq!(
            best_bits(top_pass::<K>, scores),
            best_bits(a_row_at_a_time::<K>, scores),
            "{K} slots over {scores:?}"
        );
    }
    fn held_at_every_count(scores: &[f32]) {
        held::<1>(scores);
        held::<TRACE_TOP>(scores);
        // Five is `MAX_TARGETS + 1`, the slots of the ranked draw's `best_five`.
        held::<5>(scores);
    }
    let values = [
        0.0f32,
        -0.0,
        0.25,
        0.5,
        0.5,
        0.75,
        1.0,
        -1.0e-40,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    for round in 0..3_000usize {
        let rows = if round % 10 == 9 {
            64 + next() % 600
        } else {
            round % 41
        };
        let among = if round % 3 == 0 {
            3
        } else {
            values.len() - round % 2
        };
        let scores: Vec<f32> = (0..rows).map(|_| values[next() % among]).collect();
        held_at_every_count(&scores);
    }
    for rows in [0usize, 1, 4, 5, 6, 7, 8, 9, 16, 17, 64, 512] {
        let rising: Vec<f32> = (0..rows).map(|row| row as f32).collect();
        let falling: Vec<f32> = rising.iter().rev().copied().collect();
        held_at_every_count(&rising);
        held_at_every_count(&falling);
        held_at_every_count(&vec![0.5; rows]);
        for place in 0..rows.min(40) {
            for odd in [1.0f32, 0.25, f32::NAN] {
                let mut scores = vec![0.5f32; rows];
                scores[place] = odd;
                held_at_every_count(&scores);
            }
        }
    }
}

#[test]
fn the_best_scores_of_a_draw_are_the_best_scores_of_a_pass() {
    fn held<const K: usize>(scores: &[f32]) {
        assert_eq!(
            best_bits(top_drawn::<K>, scores),
            best_bits(top_pass::<K>, scores),
            "{scores:?}"
        );
        if !scores.iter().any(|score| score.is_nan()) {
            assert_eq!(
                best_bits(top_keyed::<K>, scores),
                best_bits(top_pass::<K>, scores),
                "{scores:?}"
            );
        }
    }
    let values = [
        0.0f32,
        -0.0,
        0.25,
        0.5,
        0.5,
        0.75,
        1.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let under = [
        -0.0f32,
        -1.0e-40,
        -0.25,
        -0.25,
        -1.0,
        -3.5,
        f32::MIN,
        f32::NEG_INFINITY,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for round in 0..4_000usize {
        let scores: Vec<f32> = (0..round % 41)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let pick = (state >> 33) as usize;
                match round % 4 {
                    3 => under[pick % under.len()],
                    _ => values[pick % (values.len() - round % 2)],
                }
            })
            .collect();
        held::<1>(&scores);
        held::<TRACE_TOP>(&scores);
        held::<5>(&scores);
    }
}

#[test]
fn a_list_past_the_keys_places_is_read_as_the_pass_reads_it() {
    let last = 1usize << PLACE_BITS;
    for len in [last - 1, last, last + 1, last + 7] {
        let mut scores = vec![0.25f32; len];
        scores[0] = 1.0;
        for (back, score) in [1.0f32, 0.5, 0.75, 1.0, 0.5].into_iter().enumerate() {
            scores[len - 1 - back] = score;
        }
        let mut drawn = [(usize::MAX, f32::NEG_INFINITY); 5];
        let mut pass = drawn;
        assert_eq!(top_drawn(&scores, &mut drawn), top_pass(&scores, &mut pass));
        assert_eq!(drawn, pass, "{len} rows");
    }
}

#[test]
fn a_draws_trace_names_its_best_rows_as_a_passes_trace_does() {
    let pool = pool_of(60, |_| false);
    let facts = request(7);
    let kept: Vec<u32> = (0..60u32).rev().step_by(3).collect();
    assert!(kept.len() >= KEYED_FROM);
    let scores: Vec<f32> = kept.iter().map(|&row| (row % 7) as f32 / 8.0).collect();
    let pass = trace_of(3, &facts, &PoolFacts::default(), &pool, &kept, &scores);
    let draw = trace_drawn(3, &facts, &PoolFacts::default(), &pool, &kept, &scores);
    assert_eq!(usize::from(pass.top_len), TRACE_TOP);
    assert_eq!(draw.survivors, Survivors::NOT_COUNTED);
    assert_eq!(
        Trace {
            survivors: pass.survivors,
            ..draw
        },
        pass
    );
}

#[test]
fn a_sample_under_eight_draws_from_sixteen_rows_on() {
    let engine = two_samples();
    let holders = [holding(0, 12)];
    let facts = RequestFacts {
        model: "narrow",
        ..naming(1, &holders)
    };
    for (rows, drew) in [(9, false), (12, false), (15, false), (16, true)] {
        let got = drawn(&engine, &facts, &pool_of(rows, |_| false));
        assert_eq!(got.trace().drew_first(), drew, "{rows} rows");
    }
}

fn best_doc(profile: &str) -> Engine {
    let json = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{profile}}},"bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    serde_json::from_str::<PolicySpec>(&json)
        .expect("valid policy json")
        .validate()
        .expect("policy validates")
}

#[test]
fn unfiltered_scorerless_best_draws_first_and_matches_whole_pass() {
    let engine = best_doc(r#"{"pick":"best"}"#);
    for rows in [8u32, 15, 16, 64] {
        let pool = pool_of(rows, |_| false);
        for seed in 0..64u64 {
            let facts = request(seed ^ u64::from(rows) << 32);
            let got = drawn(&engine, &facts, &pool);
            let pass = whole_pass(&engine, &facts, &pool);
            assert_eq!(
                got.trace().drew_first(),
                pool.len() >= DRAW_FROM,
                "{rows} rows, seed {seed}"
            );
            assert_eq!(
                positions(&got),
                positions(&pass),
                "{rows} rows, seed {seed}"
            );
            #[cfg(feature = "in-process")]
            if pool.len() >= DRAW_FROM {
                let d = engine
                    .drawn_for(&facts, &PoolFacts::default(), pool.len())
                    .expect("unfiltered scorerless best draws over unwritten rows");
                let mut buf = vec![Candidate::default(); pool.len()];
                let mut writes = 0usize;
                let decided = engine.decide_drawn::<false>(
                    d,
                    &facts,
                    &PoolFacts::default(),
                    &pool,
                    &mut buf,
                    &mut |fixed, dst| {
                        writes += 1;
                        *dst = *fixed;
                    },
                    &Constraints::default(),
                    &mut Scratch::new(),
                );
                assert_eq!(writes, MAX_TARGETS, "{rows} rows, seed {seed}");
                assert_eq!(
                    positions(&decided),
                    positions(&pass),
                    "{rows} rows, seed {seed}"
                );
            }
        }
    }
    for profile in [
        r#"{"filter":["healthy"],"pick":"best"}"#,
        r#"{"filter":["not-overloaded"],"pick":"best"}"#,
        r#"{"filter":["healthy","not-overloaded"],"pick":"best"}"#,
        r#"{"score":["least-load"],"pick":"best"}"#,
    ] {
        let engine = best_doc(profile);
        let pool = pool_of(64, |_| false);
        let facts = request(7);
        assert!(
            !drawn(&engine, &facts, &pool).trace().drew_first(),
            "{profile} must not draw first"
        );
        #[cfg(feature = "in-process")]
        assert!(
            engine
                .drawn_for(&facts, &PoolFacts::default(), pool.len())
                .is_none(),
            "{profile} must not draw over unwritten rows"
        );
    }
}

#[test]
fn scorerless_best_matches_push_alike_with_shadows_canaries_and_filters() {
    let profiles = [
        (r#"{"pick":"best"}"#, false, false),
        (r#"{"filter":["healthy"],"pick":"best"}"#, true, false),
        (
            r#"{"filter":["not-overloaded"],"pick":"best"}"#,
            false,
            true,
        ),
        (
            r#"{"filter":["healthy","not-overloaded"],"pick":"best"}"#,
            true,
            true,
        ),
    ];
    let pools = |rows: u32| -> Vec<(&'static str, Vec<Candidate>)> {
        let overloaded = |pred: fn(u32) -> bool| -> Vec<Candidate> {
            (0..rows)
                .map(|i| Candidate {
                    health: Health {
                        healthy: !pred(i),
                        overloaded: i % 5 == 1,
                        ..Health::default()
                    },
                    ..candidate(i, i % 5)
                })
                .collect()
        };
        vec![
            ("all-open", pool_of(rows, |_| false)),
            ("some-unhealthy", pool_of(rows, |i| i % 7 == 2)),
            ("mixed-vetoes", overloaded(|i| i % 11 == 3)),
        ]
    };
    for (profile_json, checks_health, checks_overload) in profiles {
        let doc = format!(
            r#"{{
                "apiVersion":"smg.policy/v1",
                "profiles":{{"live":{{"pick":"random"}},"target":{profile_json}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"live","compare":"target"}}]
            }}"#
        );
        let shadowed: Engine = serde_json::from_str::<PolicySpec>(&doc)
            .expect("valid shadow json")
            .validate()
            .expect("shadow policy validates");
        let canary_doc = format!(
            r#"{{
                "apiVersion":"smg.policy/v1",
                "profiles":{{"live":{{"pick":"random"}},"target":{profile_json}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"live","canary":{{"profile":"target","percent":50}}}}]
            }}"#
        );
        let canaried: Engine = serde_json::from_str::<PolicySpec>(&canary_doc)
            .expect("valid canary json")
            .validate()
            .expect("canary policy validates");
        let solo = best_doc(profile_json);

        for rows in [8u32, 16, 64] {
            for (fleet, pool) in pools(rows) {
                let kept: Vec<u32> = pool
                    .iter()
                    .filter(|c| {
                        (!checks_health || c.health.healthy)
                            && (!checks_overload || !c.health.overloaded)
                    })
                    .map(|c| c.position)
                    .collect();
                let scores = vec![0.0f32; kept.len()];
                for seed in 0..32u64 {
                    let facts = request(seed ^ u64::from(rows) << 32);
                    let mut expected = Targets::new();
                    Best.pick(
                        &facts,
                        &pool,
                        &kept,
                        &scores,
                        TieBand::NORMALIZED,
                        &mut expected,
                    );
                    let expected_pos: Vec<u32> = expected.iter().map(|t| t.position).collect();

                    let solo_dec = drawn(&solo, &facts, &pool);
                    assert_eq!(
                        positions(&solo_dec),
                        expected_pos,
                        "decide {profile_json} {rows} {fleet} seed {seed}"
                    );

                    let mut scratch = Scratch::new();
                    let live = shadowed.decide_keeping(
                        &facts,
                        &PoolFacts::default(),
                        &pool,
                        &Constraints::default(),
                        &mut scratch,
                    );
                    let shadow = shadowed
                        .shadow(
                            &facts,
                            &PoolFacts::default(),
                            &pool,
                            &Constraints::default(),
                            &mut scratch,
                        )
                        .expect("shadow runs");
                    assert_eq!(
                        positions(&shadow),
                        expected_pos,
                        "shadow {profile_json} {rows} {fleet} seed {seed}"
                    );
                    let pass_shadow = whole_pass(&solo, &facts, &pool);
                    assert_eq!(
                        decision::ShadowKind::of(&live, &shadow),
                        decision::ShadowKind::of(&live, &pass_shadow),
                        "shadow kind {profile_json} {rows} {fleet} seed {seed}"
                    );

                    let mut cscratch = Scratch::new();
                    let by_canary = canaried.decide_as::<false, TAKEN, true>(
                        &facts,
                        &PoolFacts::default(),
                        &pool,
                        &Constraints::default(),
                        &mut cscratch,
                    );
                    assert_eq!(
                        positions(&by_canary),
                        expected_pos,
                        "canary {profile_json} {rows} {fleet} seed {seed}"
                    );
                }
            }
        }
    }
}

#[test]
fn concurrent_hard_draws_synchronized_at_first_probe_receive_distinct_primaries() {
    use std::sync::{Arc, Barrier};

    let turns = Arc::new(RoundRobin::new());
    let pool = pool_of(8, |_| false);
    let hard = HardExclusions {
        places: &[0],
        ..HardExclusions::default()
    };
    let retry_key = 0x51a7_cafe_1234_5678u64;
    let barrier = Arc::new(Barrier::new(2));

    let primaries: Vec<u32> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let turns = Arc::clone(&turns);
                let pool = &pool;
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut kept = Vec::new();
                    let mut synced = false;
                    let drew = draw_turns_hard(
                        &turns,
                        retry_key,
                        pool,
                        None,
                        &hard,
                        None,
                        &[],
                        &mut |_| {
                            if !synced {
                                synced = true;
                                barrier.wait();
                            }
                            true
                        },
                        &mut kept,
                    );
                    assert!(drew, "concurrent hard draw must succeed after retry");
                    kept[0]
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("draw thread"))
            .collect()
    });
    assert_ne!(
        primaries[0], primaries[1],
        "overlapping draws must receive distinct primaries, got {primaries:?}"
    );
    assert_ne!(primaries[0], 0);
    assert_ne!(primaries[1], 0);

    let mut third_kept = Vec::new();
    let drew_third = draw_turns_hard(
        &turns,
        retry_key,
        &pool,
        None,
        &hard,
        None,
        &[],
        &mut |_| true,
        &mut third_kept,
    );
    assert!(drew_third);
    assert!(
        !primaries.contains(&third_kept[0]),
        "cursor must advance twice across both concurrent draws: {primaries:?} then {}",
        third_kept[0]
    );
}

#[test]
fn concurrent_contended_draws_starting_on_excluded_slot_receive_distinct_primaries_without_skip() {
    use std::sync::{Arc, Barrier};

    use crate::policies::round_robin::FORCE_COMMIT_LOSSES;

    let turns = Arc::new(RoundRobin::new());
    let pool = pool_of(8, |_| false);
    let retry_key = 0x51a7_cafe_9988_7766u64;
    // Align the initial cursor onto hard-excluded slot `excl`.
    let start_slot = (turns.peek(retry_key) as usize) % pool.len();
    let excl = [start_slot as u32];
    let hard = HardExclusions {
        places: &excl,
        ..HardExclusions::default()
    };
    let barrier = Arc::new(Barrier::new(2));

    let primaries: Vec<u32> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let turns = Arc::clone(&turns);
                let pool = &pool;
                let hard = &hard;
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    FORCE_COMMIT_LOSSES.with(|n| n.set(2));
                    let mut kept = Vec::new();
                    let mut calls = 0u32;
                    let drew = draw_turns_hard(
                        &turns,
                        retry_key,
                        pool,
                        None,
                        hard,
                        None,
                        &[],
                        &mut |_| {
                            calls += 1;
                            if calls == 2 {
                                barrier.wait();
                            }
                            true
                        },
                        &mut kept,
                    );
                    FORCE_COMMIT_LOSSES.with(|n| n.set(0));
                    assert!(
                        drew,
                        "contended draw starting on excluded slot must succeed"
                    );
                    kept[0]
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("draw thread"))
            .collect()
    });
    let s1 = ((start_slot + 1) % pool.len()) as u32;
    let s2 = ((start_slot + 2) % pool.len()) as u32;
    let s3 = ((start_slot + 3) % pool.len()) as u32;
    assert_ne!(
        primaries[0], primaries[1],
        "contended draws starting on excluded slot must receive distinct primaries: {primaries:?}"
    );
    assert!(
        (primaries[0] == s1 && primaries[1] == s2) || (primaries[0] == s2 && primaries[1] == s1),
        "expected primaries {{{s1}, {s2}}}, got {primaries:?}"
    );

    let mut third_kept = Vec::new();
    let drew_third = draw_turns_hard(
        &turns,
        retry_key,
        &pool,
        None,
        &hard,
        None,
        &[],
        &mut |_| true,
        &mut third_kept,
    );
    assert!(drew_third);
    assert_eq!(
        third_kept[0], s3,
        "cursor must stand at the next survivor {s3} without skipping"
    );
}
