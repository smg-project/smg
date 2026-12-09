//! Round robin's rotation: its turns behind refused rows, one rotation a
//! request under `delegate`, and one of its own for a new epoch and a list.

use super::*;

#[test]
fn round_robin_turns_the_pool_and_shares_the_refused_rows_turns() {
    let engine = preset("round_robin");
    let mut scratch = Scratch::new();
    let mut turn = |pool: &[Candidate], model: &'static str| {
        let facts = RequestFacts {
            model,
            ..request(0)
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            pool,
            &Constraints::default(),
            &mut scratch,
        );
        positions(&decision)
    };
    // No row refused: a turn of the pool visits every row once, in the
    // host's order, and the rows behind the pick are its alternates.
    let ready = pool_of(32, |_| false);
    let start = turn(&ready, "a")[0];
    for step in 1..=32u32 {
        let rows = turn(&ready, "a");
        let want: Vec<u32> = (0..4).map(|k| (start + step + k) % 32).collect();
        assert_eq!(rows, want, "step {step}");
    }
    // Another model's pool turns its own rotation: its decisions take
    // no turn of the first.
    let other = turn(&ready, "b")[0];
    assert_eq!(turn(&ready, "a")[0], (start + 33) % 32);
    assert_eq!(turn(&ready, "b")[0], (other + 1) % 32);
    // Three rows refused, twenty turns of the pool: a kept row takes its
    // own twenty turns and an even share of the refused rows' sixty.
    let pool = pool_of(32, |i| [3, 7, 11].contains(&i));
    let mut picks = [0u32; 32];
    for _ in 0..32 * 20 {
        picks[turn(&pool, "c")[0] as usize] += 1;
    }
    for (row, &n) in picks.iter().enumerate() {
        if [3, 7, 11].contains(&row) {
            assert_eq!(n, 0, "a refused row picked");
        } else {
            assert!((22..=23).contains(&n), "row {row}: {picks:?}");
        }
    }
}

/// Under a sessions rule that leaves a new session to the profile
/// (`delegate`), round robin turns one rotation for every request it
/// places. A request with no session value, a new session and a session
/// at its cap take the pool's rows one after the other: under the
/// draw's floor, at it and above it, and under a profile whose plain
/// request is not the draw's, since its scorer reads the rows together.
/// A session's pass counted its survivors, and a turn that lands on a
/// refused row is left to the stages. So is a request its host holds to
/// places, as its plain request draws nothing. Where a soft filter
/// refuses every row and steps aside, the draw keeps nobody for either
/// kind of request, and both take the survivors' rotation. On a fresh
/// engine each, a new session is decided as a request with no session
/// value is: by the draw where the turn's row is kept, its trace the
/// draw's with the pass's count, and by the stages where a filter, a
/// host's filter or the host's veto refuses that row. A row the pass
/// refused is not taken at the turn, whatever its filter says of it
/// there. A host's picker that takes turns and orders nothing of its
/// draw is the stages' too.
/// `random` takes no turn: the stages alone place its new session.
///
/// The classic router asks one function for all three kinds of request,
/// and so steps the same counters
/// (`model_gateway/src/policies/round_robin.rs:142-167`): for a request
/// with no session value at `model_gateway/src/policies/registry.rs:471`,
/// for a new session at `:581` and for a session over its cap at `:552`.
#[test]
fn round_robin_under_delegate_turns_one_rotation_for_every_request() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let scored = || Profile {
        scorers: vec![WeightedScorer {
            scorer: Box::new(Handed(Arc::default())),
            weight: 1.0,
        }],
        ..round_robin_profile()
    };
    assert!(draws_first(&round_robin_profile()) && !draws_first(&scored()));
    let sizes = [DRAW_FROM - 1, DRAW_FROM, 64].map(|rows| (rows, false));
    for profile in [round_robin_profile as fn() -> Profile, scored] {
        // The last pool is held to its every place.
        for (rows, held) in sizes.into_iter().chain([(DRAW_FROM, true)]) {
            let engine = session_engine_of(profile(), SESSIONS);
            let pool = pool_of(rows as u32, |_| false);
            let every: Vec<u32> = (0..rows as u32).collect();
            let mut scratch = Scratch::new();
            let mut turn = |pool: &[Candidate], key: Option<u64>| {
                let mut facts = request(0);
                if let Some(key) = key {
                    facts.session_key = Identity::hashed(key);
                }
                let shared = PoolFacts::default();
                let cx = Constraints {
                    places: held.then_some(&every[..]),
                    ..Constraints::default()
                };
                let decision = engine.decide(&facts, &shared, pool, &cx, &mut scratch);
                let pick = decision.pick().expect("a pick");
                let target = *pick.targets.first().expect("a target");
                if key.is_some() {
                    assert!(!pick.trace.drew_first(), "a session's pass counted");
                    let lease = Lease {
                        session: facts.session(),
                        session_verdict: pick.session_verdict,
                        ..Lease::default()
                    };
                    engine.on_dispatched(&lease, &target, Side::Single, 0);
                }
                target.position as usize
            };
            let first = turn(&pool, None);
            let pinned = turn(&pool, Some(1));
            let mut places = vec![first, pinned, turn(&pool, None)];
            // The session's worker carries the rule's cap of its requests.
            let mut capped = pool.clone();
            capped[pinned].session_in_flight = SESSIONS.inflight_cap;
            places.push(turn(&capped, Some(1)));
            places.push(turn(&pool, None));
            places.push(turn(&pool, Some(2)));
            let in_turn: Vec<usize> = (0..6).map(|step| (first + step) % rows).collect();
            assert_eq!(places, in_turn, "{rows} rows, held {held}");
            // A turn that lands on a refused row is left to the stages,
            // and every other turn of the pool is taken where it is asked.
            let ailing = pool_of(rows as u32, |row| row == 3);
            let keys = 10..10 + rows as u64;
            let lands: Vec<usize> = keys.map(|key| turn(&ailing, Some(key))).collect();
            assert!(!lands.contains(&3), "{rows} rows, held {held}: {lands:?}");
            let asked = draws_first(&profile()) && rows >= DRAW_FROM && !held;
            let taken = |(step, &row): (usize, &usize)| {
                !asked || [3, row].contains(&((first + 6 + step) % rows))
            };
            assert!(lands.iter().enumerate().all(taken), "{rows}: {lands:?}");
        }
    }
    // A soft filter that refuses every row steps aside, and the pass
    // keeps them all. A request with no session value is refused at its
    // draw there, which asks every filter of the row it lands on, and
    // falls to the survivors' rotation. A new session falls to it too.
    let untried = || Profile {
        filters: vec![Box::new(Healthy), Box::new(NotTried)],
        ..round_robin_profile()
    };
    assert!(draws_first(&untried()));
    let engine = session_engine_of(untried(), SESSIONS);
    let pool = pool_of(DRAW_FROM as u32, |_| false);
    let excluded: Vec<_> = pool.iter().map(|row| row.id).collect();
    let cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let mut scratch = Scratch::new();
    let mut turn = |key: Option<u64>| {
        let mut facts = request(0);
        if let Some(key) = key {
            facts.session_key = Identity::hashed(key);
        }
        let decision = engine.decide(&facts, &PoolFacts::default(), &pool, &cx, &mut scratch);
        positions(&decision)[0] as usize
    };
    let first = turn(None);
    let keyed = |step: u64| (step % 2 == 1).then_some(step);
    let places: Vec<usize> = (1..6).map(|step| turn(keyed(step))).collect();
    let in_turn: Vec<usize> = (1..6).map(|step| (first + step) % DRAW_FROM).collect();
    assert_eq!(places, in_turn, "a soft filter refuses every row");
    // A fresh engine's request with no session value and a fresh
    // engine's new session are decided alike. Where the turn's row is
    // kept, the session's targets are that request's draw, and its
    // trace is the draw's with the count of the session's own pass.
    // Where the turn's row is refused, the stages place both on the same
    // rows: by a filter of the fold, by a host's filter, by the host's
    // veto, with every row by a soft filter of the fold or of a host,
    // and with every row under the host's veto, which the rule lifts.
    let hosted = || Profile {
        filters: vec![Box::new(Hosted(Box::new(Healthy)))],
        ..round_robin_profile()
    };
    let hosted_untried = || Profile {
        filters: vec![
            Box::new(Hosted(Box::new(Healthy))),
            Box::new(Hosted(Box::new(NotTried))),
        ],
        ..round_robin_profile()
    };
    assert!(draws_first(&hosted()) && draws_first(&hosted_untried()));
    // A host's filter whose answer moves between two asks of one row, as
    // a filter that reads what another decision moves can: it refuses
    // `row` the first time it is asked of it, and keeps it after.
    #[derive(Debug)]
    struct Flips {
        row: u32,
        asked: AtomicBool,
    }
    impl Filter for Flips {
        fn name(&self) -> &'static str {
            "flips"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != self.row || self.asked.swap(true, Ordering::Relaxed)
        }
    }
    let shared = PoolFacts {
        generation: 7,
        ..PoolFacts::default()
    };
    let decide = |profile: Profile, pool: &[Candidate], cx: &Constraints<'_>, keyed: bool| {
        let engine = session_engine_of(profile, SESSIONS);
        let mut facts = request(5);
        if keyed {
            facts.session_key = Identity::hashed(1);
        }
        let decision = engine.decide(&facts, &shared, pool, cx, &mut Scratch::new());
        (positions(&decision), *decision.trace())
    };
    let free = Constraints::default();
    for rows in [DRAW_FROM as u32, 64] {
        let full = pool_of(rows, |_| false);
        let turn = decide(round_robin_profile(), &full, &free, false).0[0];
        // The turn's row kept, by the fold's test and by a host's filter.
        let apart = pool_of(rows, |row| row == (turn + 8) % rows);
        for profile in [round_robin_profile as fn() -> Profile, hosted] {
            let (plain, drew) = decide(profile(), &apart, &free, false);
            let (keyed, counted) = decide(profile(), &apart, &free, true);
            assert!(drew.drew_first() && plain[0] == turn, "{rows}: {plain:?}");
            assert_eq!(
                (drew.made_under(), drew.seed, drew.generation),
                (Some(0), request(5).seed, 7)
            );
            let pass = Trace {
                survivors: Survivors::counted(rows - 1),
                ..drew
            };
            assert_eq!((keyed, counted), (plain, pass), "{rows} rows");
        }
        let ailing = pool_of(rows, |row| row == turn);
        let stalled = [turn];
        let vetoed = Constraints {
            stalled: &stalled,
            ..Constraints::default()
        };
        let every: Vec<u32> = (0..rows).collect();
        let doubted = Constraints {
            stalled: &every,
            ..Constraints::default()
        };
        let ids: Vec<_> = full.iter().map(|row| row.id).collect();
        let excluded = Constraints {
            excluded: &ids,
            ..free
        };
        // A profile, its pool and what the host holds the request to.
        type State<'a> = (fn() -> Profile, &'a [Candidate], &'a Constraints<'a>);
        let refused: [State<'_>; 6] = [
            (round_robin_profile, &ailing, &free),
            (hosted, &ailing, &free),
            (round_robin_profile, &full, &vetoed),
            (untried, &full, &excluded),
            (hosted_untried, &full, &excluded),
            (round_robin_profile, &full, &doubted),
        ];
        for (state, (profile, pool, cx)) in refused.into_iter().enumerate() {
            let (plain, whole) = decide(profile(), pool, cx, false);
            let (keyed, session) = decide(profile(), pool, cx, true);
            assert!(!whole.drew_first(), "{rows} rows, state {state}");
            assert!(!plain.is_empty(), "{rows} rows, state {state}: a pick");
            assert_eq!(keyed, plain, "{rows} rows, state {state}");
            // The stages place both requests, by one trace: it says the
            // lift where every row is under the host's veto.
            let lifted = if state == 5 {
                LiftedVeto::Liveness
            } else {
                LiftedVeto::None
            };
            assert_eq!(whole.lifted, lifted, "{rows} rows, state {state}");
            assert_eq!(session, whole, "{rows} rows, state {state}");
        }
        // The row a filter refused at the pass is no survivor, whatever
        // the filter says of it at the turn: the turn does not take it.
        let flips = Profile {
            filters: vec![Box::new(Flips {
                row: turn,
                asked: AtomicBool::new(false),
            })],
            ..round_robin_profile()
        };
        let (keyed, counted) = decide(flips, &full, &free, true);
        assert!(!keyed.contains(&turn), "{rows} rows: {keyed:?}");
        assert_eq!(counted.survivors.get(), Some(rows - 1), "{rows} rows");
    }
    // A host's picker that takes turns and hands out nothing of the
    // row it drew: the stages place its new session, as they place its
    // request with no session value.
    #[derive(Debug)]
    struct Mute;
    impl Lifecycle for Mute {}
    impl Picker for Mute {
        fn name(&self) -> &'static str {
            "mute"
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            if let Some(&row) = kept.last() {
                out.push(target_of(&candidates[row as usize]));
            }
        }

        fn draws_first(&self) -> bool {
            true
        }

        fn takes_turns(&self) -> bool {
            true
        }

        fn draw_first(
            &self,
            _: &RequestFacts<'_>,
            _: &PoolFacts<'_>,
            candidates: &[Candidate],
            keep: &mut dyn FnMut(&Candidate) -> bool,
            kept: &mut Vec<u32>,
            _: &mut Draw,
        ) -> bool {
            kept.extend(
                candidates
                    .iter()
                    .find(|row| keep(row))
                    .map(|row| row.position),
            );
            !kept.is_empty()
        }

        fn order_drawn(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
    }
    let mute = || Profile {
        picker: Box::new(Mute),
        ..round_robin_profile()
    };
    assert!(draws_first(&mute()));
    let full = pool_of(DRAW_FROM as u32, |_| false);
    let last = vec![DRAW_FROM as u32 - 1];
    assert_eq!(decide(mute(), &full, &free, false).0, last);
    assert_eq!(decide(mute(), &full, &free, true).0, last);
    // `random` takes no turn. Over a pool with a row refused its draw and
    // its pick over the survivors name other rows for one seed, and its
    // new session lands where the stages alone put it: on the picker's
    // own pick over the survivors, by the request's seed.
    let random = || Profile {
        picker: Box::new(Random),
        ..round_robin_profile()
    };
    let ailing = pool_of(DRAW_FROM as u32, |row| row == 3);
    let survivors: Vec<u32> = (0..DRAW_FROM as u32).filter(|row| *row != 3).collect();
    for seed in 0..8 {
        let facts = RequestFacts {
            session_key: Identity::hashed(1),
            ..request(seed)
        };
        let placed = drawn(&session_engine_of(random(), SESSIONS), &facts, &ailing);
        let mut alone = Targets::new();
        Random.pick(&facts, &ailing, &survivors, &[], TieBand(0.0), &mut alone);
        let alone: Vec<u32> = alone.iter().map(|target| target.position).collect();
        assert_eq!(positions(&placed), alone, "seed {seed}");
    }
}

/// A binding of the single plan decides a request of any phase, and
/// its round robin turns one rotation for both kinds of request at
/// each: a request with no session value draws the pool's turn whatever
/// its phase says, so a new session takes that turn too. A set narrowed
/// to a side of a pair alone takes none.
#[test]
fn round_robin_under_delegate_turns_one_rotation_at_every_phase_of_the_single_plan() {
    let rows = DRAW_FROM + 4;
    let pool = pool_of(rows as u32, |_| false);
    for phase in PHASES {
        let engine = session_engine_of(round_robin_profile(), SESSIONS);
        let mut scratch = Scratch::new();
        let mut turn = |key: Option<u64>| {
            let facts = RequestFacts {
                phase,
                session_key: key.map_or(Identity::NONE, Identity::hashed),
                ..request(0)
            };
            let (shared, cx) = (PoolFacts::default(), Constraints::default());
            let decision = engine.decide(&facts, &shared, &pool, &cx, &mut scratch);
            positions(&decision)[0] as usize
        };
        let first = turn(None);
        let keys = [Some(1), None, Some(2), Some(3), None];
        let places: Vec<usize> = keys.into_iter().map(&mut turn).collect();
        let in_turn: Vec<usize> = (1..6).map(|step| (first + step) % rows).collect();
        assert_eq!(places, in_turn, "{phase:?}");
    }
}

#[test]
fn a_pick_that_stands_keeps_its_turn_behind_a_run_of_refused_rows() {
    // Row 4 is kept and the twelve rows behind it are not: the walk for
    // alternates meets the bound, and the pick stands with none.
    let pool = pool_of(32, |i| (5..17).contains(&i));
    let engine = preset("round_robin");
    let mut scratch = Scratch::new();
    let mut picks = [0u32; 32];
    let mut alone = 0;
    for _ in 0..32 * 10 {
        let decision = engine.decide(
            &request(0),
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut scratch,
        );
        let rows = positions(&decision);
        picks[rows[0] as usize] += 1;
        if rows == [4] {
            alone += 1;
            assert!(decision.trace().drew_first());
        }
    }
    assert_eq!(alone, 10, "row 4's own turns, one a turn of the pool");
    // Twelve refused turns a turn of the pool, shared by twenty rows.
    for (row, &n) in picks.iter().enumerate() {
        if (5..17).contains(&row) {
            assert_eq!(n, 0);
        } else {
            assert!((16..=16).contains(&n), "row {row}: {picks:?}");
        }
    }
}

#[test]
fn a_pool_under_a_new_membership_epoch_turns_its_own_rotation() {
    let engine = preset("round_robin");
    let ready = pool_of(32, |_| false);
    let mut scratch = Scratch::new();
    let mut turn = |epoch: u64| {
        let pool = PoolFacts {
            membership_epoch: epoch,
            ..PoolFacts::default()
        };
        let cx = Constraints::default();
        let decision = engine.decide(&request(0), &pool, &ready, &cx, &mut scratch);
        positions(&decision)[0]
    };
    let old = turn(1);
    for step in 1..=5 {
        assert_eq!(turn(1), (old + step) % 32, "step {step}");
    }
    // A membership write moves the epoch: another list of rows stands
    // behind the pool's key, and it turns a rotation of its own.
    let new = turn(2);
    for step in 1..=3 {
        assert_eq!(turn(2), (new + step) % 32, "step {step}");
    }
    // The old epoch's rotation stands where its last decision left it.
    assert_eq!(turn(1), (old + 6) % 32);
}

#[test]
fn two_lists_of_one_pool_each_turn_their_own_rotation() {
    // Two lists behind one model and phase, asked through one engine,
    // each pair apart by one word of the key: two callers' lists of one
    // pool that the host names apart, as where a pool holds host-local
    // rows; two lists of two sizes; a pool's list before a membership
    // write and after it.
    let engine = preset("round_robin");
    let mut scratch = Scratch::new();
    for (sizes, reaches, epochs) in [
        ([16u32, 16], [1, 2], [1, 1]),
        ([16, 32], [0, 0], [1, 1]),
        ([16, 16], [0, 0], [2, 3]),
    ] {
        let lists = sizes.map(|rows| pool_of(rows, |_| false));
        let mut drawn = sizes.map(|rows| vec![0u32; rows as usize]);
        let mut ask = |list: usize, drawn: &mut [Vec<u32>; 2]| {
            let pool = PoolFacts {
                membership_epoch: epochs[list],
                reach: reaches[list],
                ..PoolFacts::default()
            };
            let cx = Constraints::default();
            let decision = engine.decide(&request(0), &pool, &lists[list], &cx, &mut scratch);
            assert!(decision.trace().drew_first());
            drawn[list][positions(&decision)[0] as usize] += 1;
        };
        // Their asks reach one engine in turn: one rotation turned by
        // both would draw every other row of each list.
        for turn in 0..64 {
            ask(turn % 2, &mut drawn);
        }
        for (rows, drawn) in sizes.iter().zip(&drawn) {
            assert!(
                drawn.iter().all(|&n| n == 32 / rows),
                "{sizes:?}: {drawn:?}"
            );
        }
        // And as a coin falls: each list's turn is still its own, so no
        // two of its rows are more than one decision apart.
        let mut coin = Draw::new(11);
        for _ in 0..320 {
            ask((coin.next_u64() & 1) as usize, &mut drawn);
        }
        for drawn in &drawn {
            let least = drawn.iter().copied().min().unwrap_or(0);
            let most = drawn.iter().copied().max().unwrap_or(0);
            assert!(most - least <= 1, "{sizes:?}: {drawn:?}");
        }
    }
}
