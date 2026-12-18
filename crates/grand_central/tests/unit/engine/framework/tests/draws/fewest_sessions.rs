//! `fewest-sessions` reads each row's own key count, so it permits the picker's draws.
//! See `draws` for the shared seed and uniformity checks.

use super::*;
use crate::stages::scorers::FewestSessions;

fn by_sessions(picker: Box<dyn Picker>) -> Profile {
    Profile {
        name: "by-sessions".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(FewestSessions),
            weight: 1.0,
        }],
        picker,
    }
}

/// `single_binding` matches every model.
fn engine_of(profile: Profile) -> Engine {
    Engine::new(vec![profile], vec![single_binding()], 1, Needs::default())
}

fn two_by_sessions() -> Engine {
    engine_of(by_sessions(Box::new(PowerOfTwo)))
}

fn keyed(rows: u32, refused: fn(u32) -> bool, keys: fn(u16) -> u16) -> Vec<Candidate> {
    (0u16..)
        .zip(pool_of(rows, refused))
        .map(|(at, row)| Candidate {
            active_sessions: keys(at),
            ..row
        })
        .collect()
}

#[test]
fn a_pick_of_two_over_fewest_sessions_draws_the_whole_passs_two_rows() {
    let engine = two_by_sessions();
    assert!(draws_first(&engine.profiles[0]));
    let mut tied = 0u32;
    for rows in [DRAW_FROM as u32, 64, 512] {
        let pool = keyed(rows, |_| false, |at| at / 2);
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
                assert!(got[0] / 2 < got[1] / 2, "{at}: the fewer keys lead");
            }
            assert_eq!(got, want, "{at}: the pass's two rows");
        }
    }
    assert!(tied > 0, "no two drawn rows tied");
}

#[test]
fn behind_refused_rows_a_pick_of_two_over_fewest_sessions_keeps_its_law_and_no_seeds_pair() {
    type Road = fn(&Engine, &RequestFacts<'_>, &[Candidate]) -> Decision;
    const DECISIONS: u32 = 26_000;
    const NOT_READY: [u32; 3] = [3, 7, 11];
    let engine = two_by_sessions();
    let pool = keyed(16, |at| NOT_READY.contains(&at), |_| 0);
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
        for (row, &led) in (0u32..).zip(&first) {
            if NOT_READY.contains(&row) {
                assert_eq!(led, 0, "{road}: a refused row handed out");
            } else {
                assert!(led.abs_diff(DECISIONS / 13) < 220, "{road}: {first:?}");
            }
        }
    }
    let mut moved = 0u32;
    for seed in 0..256u64 {
        let facts = request(seed);
        let pair = |decision: &Decision| {
            let mut rows = positions(decision);
            assert_eq!(rows.len(), 2, "seed {seed}: the pick and its alternate");
            assert!(
                rows.iter().all(|row| !NOT_READY.contains(row)),
                "seed {seed}: {rows:?}"
            );
            rows.sort_unstable();
            rows
        };
        let got = pair(&drawn(&engine, &facts, &pool));
        let want = pair(&whole_pass(&engine, &facts, &pool));
        moved += u32::from(got != want);
    }
    assert!(moved > 0, "no seed named another pair behind refused rows");
}

/// In `WRITTEN_PAIR_FROM..DRAW_FROM`, a successful on-demand draw reads only two session counts.
#[cfg(feature = "in-process")]
#[test]
fn a_small_pools_pick_of_two_over_fewest_sessions_writes_the_two_rows_it_draws() {
    let engine = two_by_sessions();
    let (shared, cx) = (PoolFacts::default(), Constraints::default());
    let (mut stood, mut gave_up) = (0u32, 0u32);
    for rows in WRITTEN_PAIR_FROM..DRAW_FROM {
        let pool = keyed(rows as u32, |at| at % 5 == 2, |at| at);
        for seed in 0..64u64 {
            let facts = request(seed ^ (rows as u64) << 32);
            let at = format!("{rows} rows, seed {seed}");
            let want = drawn(&engine, &facts, &pool);
            assert!(!want.trace().drew_first(), "{at}: the whole pass");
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
                assert!(got_rows[0] < got_rows[1], "{at}: the fewer keys lead");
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
fn a_picker_that_reads_no_score_draws_beside_fewest_sessions_as_the_pass_picks() {
    type Road = fn(&Engine, &RequestFacts<'_>, &[Candidate]) -> Decision;
    let beside = |picker: Box<dyn Picker>| {
        let profile = by_sessions(picker);
        assert!(draws_first(&profile));
        engine_of(profile)
    };
    for rows in [DRAW_FROM as u32, 64] {
        let pool = keyed(rows, |_| false, |at| at % 7);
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

/// No stage reads the affinity column, so sampled `best` draws even with no rows named.
#[test]
fn a_sampled_best_draws_under_the_fewest_sessions_stage() {
    let engine = engine_of(by_sessions(Box::new(pickers::SampledBest::new(4))));
    assert_eq!(engine.sample_for("m", Phase::Single), 4);
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 0);
    let pool = keyed(64, |_| false, |at| 64 - at);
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

/// Here `session-affinity` disables sampling and uncaps both the holder and warming lists.
#[test]
fn beside_a_prefix_stage_a_sampled_best_draws_under_fewest_sessions() {
    const AFFINITY: &str = r#"{"prefix-affinity":{"weight":4}}"#;
    let beside = |stage: &str, scorer: &str| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        let profile = document.profiles.get_mut("cache_aware");
        let profile = profile.expect("the preset's profile");
        profile.score = vec![
            serde_json::from_str(stage).expect("a scorer"),
            scorer.into(),
        ];
        document.validate().expect("the document validates")
    };
    let named = |engine: &Engine| {
        let sample = engine.sample_for("m", Phase::Single);
        (sample, engine.affinity_rows_cap("m", Phase::Single))
    };
    let draws = |engine: &Engine| engine.profiles.iter().all(|profile| draws_first(profile));
    for stage in [AFFINITY, r#""warmup-slice""#] {
        let sampled = beside(stage, "fewest-sessions");
        assert!(draws(&sampled), "{stage}");
        assert_eq!(named(&sampled), (16, 16), "{stage}");
        let whole = beside(stage, "session-affinity");
        assert!(!draws(&whole), "{stage}");
        assert_eq!(named(&whole), (0, u32::MAX), "{stage}");
    }
    let sampled = beside(AFFINITY, "fewest-sessions");
    let whole = beside(AFFINITY, "session-affinity");
    let pool = keyed(64, |_| false, |at| 64 - at);
    let holders = [holding(20, 8), holding(40, 8)];
    for seed in 0..64u64 {
        let facts = naming(seed, &holders);
        let got = drawn(&sampled, &facts, &pool);
        assert!(got.trace().drew_first(), "seed {seed}: the decision drew");
        assert_eq!(got.trace().survivors.get(), None, "seed {seed}: no count");
        assert_eq!(
            lead(&got),
            Some(40),
            "seed {seed}: the holder of fewer keys"
        );
        let read = drawn(&whole, &facts, &pool);
        assert!(!read.trace().drew_first(), "seed {seed}: the pool whole");
        assert_eq!(read.trace().survivors.get(), Some(64), "seed {seed}");
    }
}
