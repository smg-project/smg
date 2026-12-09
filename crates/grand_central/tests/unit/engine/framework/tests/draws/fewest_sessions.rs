//! `fewest-sessions` behind a draw. The scorer reads a row's own count of
//! session keys, so a profile that names it draws where its picker draws.
//! The cases here hold such a draw against the whole pass, which read
//! every row for each such request before the scorer said so.

use super::*;
use crate::stages::scorers::FewestSessions;

/// A profile of the healthy rows scored by `fewest-sessions` alone, under
/// `picker`.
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

/// The engine of one profile, bound to every model.
fn engine_of(profile: Profile) -> Engine {
    Engine::new(vec![profile], vec![single_binding()], 1, Needs::default())
}

/// A pick of two over `fewest-sessions`, as a document of an operator's own
/// writes it.
fn two_by_sessions() -> Engine {
    engine_of(by_sessions(Box::new(PowerOfTwo)))
}

/// [`pool_of`] with each row's count of session keys by `keys` of its
/// place.
fn keyed(rows: u32, refused: fn(u32) -> bool, keys: fn(u16) -> u16) -> Vec<Candidate> {
    (0u16..)
        .zip(pool_of(rows, refused))
        .map(|(at, row)| Candidate {
            active_sessions: keys(at),
            ..row
        })
        .collect()
}

/// Under a pick of two the whole pass hands its scorers the two rows its
/// picker's narrowing draws. So with every row kept the draw hands out the
/// pass's two rows, at each size a draw is asked from, and the row that
/// holds fewer session keys leads on both roads. Two rows that tie are
/// ordered by a value of the seed's stream on each road, a later one under
/// the draw: either may lead. The draw writes no count of survivors.
#[test]
fn a_pick_of_two_over_fewest_sessions_draws_the_whole_passs_two_rows() {
    let engine = two_by_sessions();
    assert!(draws_first(&engine.profiles[0]));
    let mut tied = 0u32;
    for rows in [DRAW_FROM as u32, 64, 512] {
        // Two rows a count: half of the drawn pairs that are neighbours
        // tie.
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

/// Behind refused rows the two roads keep the picker's law and not one
/// pair of a seed. The whole pass draws its two rows among the rows it
/// keeps. The draw draws among every row, and again past a refused one.
/// Over 16 rows of which three are refused, each kept row leads alike on
/// both roads and no refused row is handed out: every count is equal here,
/// so the two rows drawn tie. Of 256 seeds some name another pair on the
/// draw than on the pass, and both rows of each pair are kept rows.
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
        // 2,000 a row expected, a standard deviation of 43: five of them.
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

/// Under 16 rows such a pick is asked by its draw where a host writes its
/// rows as the draw asks about them, from the first size a pick of two is.
/// A draw that asks about no refused row writes its two rows alone, and no
/// other row's count of session keys is read. One that lands on a refused
/// row ends there, and the whole pass answers: its own pick of the seed.
#[cfg(feature = "in-process")]
#[test]
fn a_small_pools_pick_of_two_over_fewest_sessions_writes_the_two_rows_it_draws() {
    let engine = two_by_sessions();
    let (shared, cx) = (PoolFacts::default(), Constraints::default());
    let (mut stood, mut gave_up) = (0u32, 0u32);
    for rows in WRITTEN_PAIR_FROM..DRAW_FROM {
        // One row in five is not ready, and no two rows hold one count.
        let pool = keyed(rows as u32, |at| at % 5 == 2, |at| at);
        for seed in 0..64u64 {
            let facts = request(seed ^ (rows as u64) << 32);
            let at = format!("{rows} rows, seed {seed}");
            // Under the draw's size a decision over rows handed written
            // is the whole pass's.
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

/// A picker that reads no score draws beside `fewest-sessions` as it draws
/// with no scorer. Over a pool whose every row is kept, `passthrough` and
/// `random` hand out the whole pass's rows for a seed, row for row: the
/// draw reads the values of the seed's stream that the pass reads, in the
/// pass's order. `round-robin` takes turns on both roads: over as many
/// turns as the pool holds rows, each row leads once.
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
        // Each road turns a rotation of its own engine's.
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

/// Beside rows a host named, `best` with a sample draws under
/// `fewest-sessions` as it draws under the other stages that read a row
/// alone: the rows drawn and named are scored among themselves, and the
/// fewest keys of them lead. Over a pool of more than twice the sample that
/// is another worker than the whole pass names, which reads every row: the
/// sample's own trade. A request no row is named for is decided over the
/// pool whole. So is every request where a host asks the engine how many
/// rows to name: no stage of this profile reads the column, and the answer
/// is none.
#[test]
fn a_sampled_best_draws_under_the_fewest_sessions_stage() {
    let engine = engine_of(by_sessions(Box::new(pickers::SampledBest::new(4))));
    assert_eq!(engine.sample_for("m", Phase::Single), 4);
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 0);
    // Fewer keys the further a row's place: no two rows hold the same
    // count, and the last row holds the fewest of the pool.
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
    let whole = drawn(&engine, &request(1), &pool);
    assert!(!whole.trace().drew_first(), "no row named: the pool whole");
    assert_eq!(positions(&whole).first(), Some(&63));
}

/// Beside `prefix-affinity` or `warmup-slice`, under the `cache_aware`
/// preset's `best` over a sample of sixteen, a profile that names
/// `fewest-sessions` keeps its sample. Its host names it a sample of rows
/// at the most in each list, and a request that names a holder is decided
/// over the rows drawn and the rows named: of two workers that hold the
/// same blocks, the one with fewer session keys leads behind every draw.
/// With `session-affinity` in that scorer's place the profile takes no
/// sample, as it took none under `fewest-sessions` before the scorer said
/// its word: its lists are named whole, and every request reads the pool.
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
    // The profile's sample, and the cap of each list its host names it.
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
