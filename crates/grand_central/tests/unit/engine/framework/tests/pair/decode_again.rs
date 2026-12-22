use super::*;

fn first_decode(decision: &Decision) -> Option<u32> {
    Some(decision.pick()?.targets.first()?.pair?.decode_position)
}

#[test]
fn a_decode_decided_alone_is_picked_among_the_partners_of_its_prefill() {
    let engine = strict_pair_engine();
    let mut prefills = classed_rows(&[1, 2]);
    prefills[1].dp_rank = 5;
    let mut decodes = classed_rows(&[1, 2, 1]);
    decodes[2].dp_rank = 3;
    let (ends, classes) = table_of(&[&[2], &[1]]);
    let decision = engine.decide_decode(
        &request(7),
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        (prefills[1].id, prefills[1].position),
        None,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let targets = &decision
        .pick()
        .expect("partners of the held prefill")
        .targets;
    assert_eq!(decodes_of(&decision), [0, 2]);
    for target in targets.iter() {
        assert_eq!(
            (target.id, target.position, target.dp_rank),
            (prefills[1].id, 1, 5)
        );
        let pair = target.pair.expect("a decode at each target");
        let row = &decodes[pair.decode_position as usize];
        assert_eq!((pair.decode_id, pair.decode_dp_rank), (row.id, row.dp_rank));
    }
}

#[test]
fn a_decode_that_joined_since_is_picked() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let prefills = classed_rows(&[1]);
    let mut decodes = classed_rows(&[1, 1]);
    let mut scratch = Scratch::new();
    let facts = request(7);
    let pool = PoolFacts::default();
    let cx = Constraints::default();
    let old = engine.decide_pair(
        &facts,
        &pool,
        PairPools {
            prefills: &prefills,
            decodes: &decodes[..1],
            ..PairPools::default()
        },
        &cx,
        &cx,
        &mut scratch,
    );
    assert_eq!(decodes_of(&old), [0]);
    decodes[0].in_flight = 7;
    let new = engine.decide_decode(
        &facts,
        &pool,
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        (prefills[0].id, prefills[0].position),
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(first_decode(&new), Some(1));
    assert_eq!(new.trace().seed, facts.seed);
}

fn decided_twice(
    engine: &Engine,
    decodes: &mut [Candidate],
    held: impl FnOnce((WorkerId, u16)) -> Option<(WorkerId, u16)>,
    meanwhile: impl FnOnce(&mut [Candidate], usize),
) -> (u32, Vec<u32>) {
    let prefills = classed_rows(&[1]);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let (facts, mut scratch) = (request(7), Scratch::new());
    let pools = PairPools {
        prefills: &prefills,
        decodes,
        ..PairPools::default()
    };
    let first = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let target = first.pick().and_then(|pick| pick.targets.first().copied());
    let target = target.expect("a pair");
    let named = target.pair.expect("a decode");
    meanwhile(&mut *decodes, named.decode_position as usize);
    let pools = PairPools {
        prefills: &prefills,
        decodes,
        ..PairPools::default()
    };
    let held = held((named.decode_id, named.decode_dp_rank));
    let again = engine.decide_decode(
        &facts,
        &pool,
        pools,
        (target.id, target.position),
        held,
        &cx,
        &mut scratch,
    );
    let again = again.pick().expect("a decode decided again");
    let again = again.targets.iter().filter_map(|target| target.pair);
    let again = again.map(|pair| pair.decode_position).collect();
    (named.decode_position, again)
}

#[test]
fn a_decode_decided_again_under_round_robin_keeps_its_first_decode() {
    type Held = fn((WorkerId, u16)) -> Option<(WorkerId, u16)>;
    let cases: [(bool, Held, bool); 4] = [
        (false, Some, true),
        (true, Some, true),
        (false, |_| None, false),
        (true, |(worker, rank)| Some((worker, rank + 2)), false),
    ];
    let cases = cases.map(|case| [(false, case), (true, case)]);
    for (scored, (ranks, held, kept)) in cases.into_iter().flatten() {
        let mut profile = round_robin_profile();
        if scored {
            profile.scorers = least_requests_profile().scorers;
        }
        let engine = pair_engine(profile);
        let mut decodes = classed_rows(&[1, 1]);
        if ranks {
            (decodes[1].id, decodes[1].dp_rank) = (decodes[0].id, 1);
        }
        let mut sent = [0; 2];
        for _ in 0..8 {
            let (first, again) = decided_twice(&engine, &mut decodes, held, |_, _| {});
            assert_eq!(again[0] == first, kept, "{ranks} {scored}");
            sent[again[0] as usize] += 1;
        }
        sent.sort_unstable();
        assert_eq!(sent, if kept { [4, 4] } else { [0, 8] }, "{ranks} {scored}");
    }
    let engine = pair_engine(Profile {
        scorers: least_requests_profile().scorers,
        ..round_robin_profile()
    });
    let (prefills, mut decodes) = (classed_rows(&[1]), classed_rows(&[1, 1]));
    decodes[0].in_flight = 5;
    let kept = engine.decide_decode(
        &request(7),
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        (prefills[0].id, prefills[0].position),
        Some((decodes[0].id, 0)),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(first_decode(&kept), Some(0));
    assert_eq!(kept.trace().top[0].0, decodes[1].id);
}

#[test]
fn a_kept_decode_leads_the_survivors_behind_it() {
    let engine = pair_engine(round_robin_profile());
    let mut decodes = classed_rows(&[1; 5]);
    for _ in 0..5 {
        let (first, again) = decided_twice(&engine, &mut decodes, Some, |_, _| {});
        let behind = (0..MAX_TARGETS as u32).map(|k| (first + k) % 5);
        assert_eq!(again, behind.collect::<Vec<_>>());
    }
    let alone = |rows: &mut [Candidate], at: usize| {
        for (i, row) in rows.iter_mut().enumerate() {
            row.health.healthy = i == at;
        }
    };
    let (first, again) = decided_twice(&engine, &mut decodes, Some, alone);
    assert_eq!(again, [first]);
}

#[test]
fn a_first_decode_a_filter_refuses_is_picked_again_by_one_turn() {
    let engine = pair_engine(round_robin_profile());
    let mut decodes = classed_rows(&[1, 1, 1]);
    let (mut firsts, mut seconds) = ([0; 3], [0; 3]);
    for _ in 0..6 {
        let unhealthy = |rows: &mut [Candidate], at: usize| rows[at].health.healthy = false;
        let (first, again) = decided_twice(&engine, &mut decodes, Some, unhealthy);
        assert_ne!(again[0], first);
        decodes[first as usize].health.healthy = true;
        firsts[first as usize] += 1;
        seconds[again[0] as usize] += 1;
    }
    assert_eq!((firsts, seconds), ([2; 3], [2; 3]));
}

/// A picker that uses scores reevaluates even a healthy first decode.
#[test]
fn a_decode_decided_again_under_a_scorer_follows_the_loads() {
    let engine = pair_engine(least_requests_profile());
    let mut decodes = classed_rows(&[1, 1]);
    decodes[1].in_flight = 3;
    let (first, again) = decided_twice(&engine, &mut decodes, Some, |_, _| {});
    assert_eq!((first, again[0]), (0, 0));
    let busy = |rows: &mut [Candidate], at: usize| rows[at].in_flight = 7;
    let (first, again) = decided_twice(&engine, &mut decodes, Some, busy);
    assert_eq!((first, again[0]), (0, 1));
}

#[test]
fn a_decode_decided_again_under_passthrough_is_the_lists_first() {
    type Held = fn((WorkerId, u16)) -> Option<(WorkerId, u16)>;
    let handed: [Held; 2] = [Some, |_| None];
    for held in handed {
        let engine = pair_engine(Profile {
            picker: Box::new(Passthrough),
            ..round_robin_profile()
        });
        let mut decodes = classed_rows(&[1, 1, 1]);
        decodes[0].health.healthy = false;
        let ahead = |rows: &mut [Candidate], _: usize| rows[0].health.healthy = true;
        let (first, again) = decided_twice(&engine, &mut decodes, held, ahead);
        assert_eq!((first, again), (1, vec![0, 1, 2]));
    }
}

#[test]
fn a_prefill_that_left_is_shed_by_name() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[1]);
    let facts = request(7);
    let decision = engine.decide_decode(
        &facts,
        &PoolFacts {
            generation: 8,
            ..PoolFacts::default()
        },
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        (WorkerId(987), 0),
        None,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(
        shed_of(&decision),
        Some((ShedReason::NoEndpoints, "prefill-gone"))
    );
    assert_eq!(decision.trace().made_under(), Some(0));
    assert_eq!(
        (decision.trace().seed, decision.trace().generation),
        (facts.seed, 8)
    );
}

#[test]
fn a_decode_decided_alone_runs_no_prefill_stage() {
    let engine = Engine::new(
        vec![strict_profile(), least_requests_profile()],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let mut prefills = classed_rows(&[1]);
    prefills[0].health.healthy = false;
    let mut decodes = classed_rows(&[1, 1]);
    decodes[0].in_flight = 7;
    let facts = request(7);
    assert_eq!(
        shed_of(&decide_pair(&engine, &prefills, &decodes)),
        Some((ShedReason::NoEndpoints, "healthy"))
    );
    let decision = engine.decide_decode(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_affinity: &held(&[0, 0]),
            ..PairPools::default()
        },
        (prefills[0].id, prefills[0].position),
        None,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let pick = decision.pick().expect("the decode runs on its own");
    assert_eq!(first_decode(&decision), Some(1));
    assert_eq!(pick.session_verdict, SessionVerdict::None);
}

#[test]
fn a_decode_call_checks_the_decode_view_and_binding() {
    #[derive(Debug)]
    struct Shown(Arc<Mutex<Vec<Phase>>>);

    impl Lifecycle for Shown {}

    impl DecisionScope for Shown {
        fn open(&self, facts: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
            if let Ok(mut phases) = self.0.lock() {
                phases.push(facts.phase);
            }
        }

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

    let phases = Arc::new(Mutex::new(Vec::new()));
    let engine = Engine::new(
        vec![Profile {
            filters: vec![Box::new(Shown(Arc::clone(&phases)))],
            ..least_requests_profile()
        }],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[1]);
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let facts = request(3);
    let cx = Constraints::default();
    let decide =
        |engine: &Engine, facts: &RequestFacts<'_>, pools: PairPools<'_>, cx: &Constraints<'_>| {
            engine.decide_decode(
                facts,
                &PoolFacts::default(),
                pools,
                (prefills[0].id, prefills[0].position),
                None,
                cx,
                &mut Scratch::new(),
            )
        };
    let column = held(&[1, 2]);
    let bad_pool = PairPools {
        decode_affinity: &column,
        ..pools
    };
    let bad_req = RequestFacts {
        affinity: &column[..1],
        ..facts
    };
    let mask = Constraints {
        stalled: &[0],
        ..cx
    };
    for (decision, stage) in [
        (decide(&engine, &bad_req, pools, &cx), "affinity-column"),
        (decide(&engine, &facts, bad_pool, &cx), "affinity-column"),
        (decide(&strict_engine(), &facts, pools, &cx), "binding"),
        (decide(&engine, &facts, pools, &mask), "written-rows"),
    ] {
        assert_eq!(
            shed_of(&decision),
            Some((ShedReason::PolicyDeclined, stage))
        );
        // The trace names a profile only after resolution.
        let under = (stage == "written-rows").then_some(0);
        assert_eq!(decision.trace().made_under(), under, "{stage}");
    }
    // A missing prefill is checked before constraints are read.
    let left = engine.decide_decode(
        &facts,
        &PoolFacts::default(),
        pools,
        (WorkerId(u64::MAX), 0),
        None,
        &mask,
        &mut Scratch::new(),
    );
    assert_eq!(
        shed_of(&left),
        Some((ShedReason::NoEndpoints, "prefill-gone"))
    );
    assert!(phases.lock().expect("the phases shown").is_empty());
    assert!(decide(&engine, &facts, pools, &cx).pick().is_some());
    assert_eq!(*phases.lock().expect("the phases shown"), [Phase::Decode]);
}

#[test]
fn a_decode_a_retry_just_tried_still_partners_its_prefill() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[1]);
    let tried = [decodes[0].id];
    let decode_cx = Constraints {
        excluded: &tried,
        ..Constraints::default()
    };
    for table in [PairTable::default(), PairTable::new(&[1], &[1])] {
        let decision = engine.decide_pair(
            &RequestFacts {
                model: "m",
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                table,
                ..PairPools::default()
            },
            &Constraints::default(),
            &decode_cx,
            &mut Scratch::new(),
        );
        assert_eq!(decodes_of(&decision), [0], "{decision:?}");
    }
}

#[test]
fn a_decode_handed_its_pairs_first_seed_follows_the_canary_by_it() {
    let profiles = vec![least_requests_profile(), least_requests_profile()];
    let mut engine = Engine::new(profiles, vec![pair_binding()], 1, Needs::default());
    let canary = engine.decides_a_pairs_share(0, [Some(1), Some(1), None], CanaryBy::Share(50));
    assert_eq!(canary, Ok(()));
    let (prefills, decodes) = (classed_rows(&[1]), classed_rows(&[1, 1]));
    let pools = || PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx, held) = (
        PoolFacts::default(),
        Constraints::default(),
        (prefills[0].id, prefills[0].position),
    );
    let mut scratch = Scratch::new();
    let drawn = |seed: u64| Draw::for_stage(seed, "canary").next_u64() % 100 < 50;
    let mut taken = 0;
    for first in 0..64 {
        let own = (first + 1..).find(|&own| drawn(own) != drawn(first));
        let facts = RequestFacts {
            seed: own.expect("a seed of the other side"),
            ..request(0)
        };
        let scratch = &mut scratch;
        let followed =
            engine.decide_decode_held(&facts, &pool, pools(), held, None, first, &cx, scratch);
        let under = u16::from(drawn(first));
        assert_eq!(followed.trace().profile, under, "first seed {first}");
        let alone = engine.decide_decode(&facts, &pool, pools(), held, None, &cx, scratch);
        assert_eq!(alone.trace().profile, 0, "no first seed, behind {first}");
        taken += u32::from(drawn(first));
    }
    assert!(
        (16..=48).contains(&taken),
        "{taken} of 64 seeds at a share of 50"
    );
}

#[test]
fn a_decode_decision_reads_its_pairs_canarys_decode_profile() {
    #[derive(Debug)]
    struct Counted;

    impl Filter for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }

        fn needs(&self) -> Needs {
            Needs {
                loads: true,
                ..Needs::default()
            }
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            facts.in_flight(c) == 0
        }
    }

    let reporting = Profile {
        filters: vec![Box::new(Counted)],
        ..least_requests_profile()
    };
    let mut engine = Engine::new(
        vec![least_requests_profile(), reporting],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let reads = |engine: &Engine| {
        let (needs, _, by_reports) = engine.reads_for("m", Phase::Decode);
        let rows = engine.needs_rows();
        let row = rows.iter().find(|(_, phase, _)| *phase == Phase::Decode);
        let row = row.is_some_and(|(_, _, needs)| needs.loads);
        [needs.loads, by_reports, row]
    };
    assert_eq!(reads(&engine), [false; 3]);
    let sides = [None, Some(1), None];
    let canary = engine.decides_a_pairs_share(0, sides, CanaryBy::Share(50));
    assert_eq!(canary, Ok(()));
    assert_eq!(reads(&engine), [true; 3]);
    assert!(engine.canary_at(0).is_none(), "a side asked by itself");
}

#[derive(Debug)]
struct Opens(Arc<Mutex<Vec<(Phase, usize)>>>);

impl Lifecycle for Opens {}

impl DecisionScope for Opens {
    fn open(&self, facts: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        if let Ok(mut opened) = self.0.lock() {
            opened.push((facts.phase, rows.len()));
        }
    }

    fn close(&self) {}
}

impl Filter for Opens {
    fn name(&self) -> &'static str {
        "opens"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

struct Canaried {
    engine: Engine,
    opened: Arc<Mutex<Vec<(Phase, usize)>>>,
    prefills: Vec<Candidate>,
    decodes: Vec<Candidate>,
}

impl Canaried {
    fn new(sides: [Option<u16>; 2], shows: usize) -> Self {
        let opened = Arc::new(Mutex::new(Vec::new()));
        let mut profiles = vec![least_requests_profile(), least_requests_profile()];
        let stage = Opens(Arc::clone(&opened));
        profiles[shows].filters.push(Box::new(stage));
        let mut engine = Engine::new(profiles, vec![pair_binding()], 1, Needs::default());
        let sides = [sides[0], sides[1], None];
        let canary = engine.decides_a_pairs_share(0, sides, CanaryBy::Share(50));
        assert_eq!(canary, Ok(()));
        Self {
            engine,
            opened,
            prefills: paired(2),
            decodes: paired(3),
        }
    }

    fn pools(&self) -> PairPools<'_> {
        PairPools {
            prefills: &self.prefills,
            decodes: &self.decodes,
            ..PairPools::default()
        }
    }

    fn seed(taken: bool) -> u64 {
        let drawn = |seed: &u64| Draw::for_stage(*seed, "canary").next_u64() % 100 < 50;
        let seed = (0..).find(|seed| drawn(seed) == taken);
        seed.expect("a seed on each side of a share of fifty")
    }

    fn first(&self, seed: u64, [cx, decode_cx]: [&Constraints<'_>; 2]) -> Decision {
        let facts = RequestFacts { seed, ..request(0) };
        let (pool, scratch) = (PoolFacts::default(), &mut Scratch::new());
        self.engine
            .decide_pair(&facts, &pool, self.pools(), cx, decode_cx, scratch)
    }

    fn again(&self, first_seed: u64, decode_cx: &Constraints<'_>) -> Decision {
        let held = (self.prefills[0].id, self.prefills[0].position);
        let pool = PoolFacts::default();
        let (facts, pools, scratch) = (request(0), self.pools(), &mut Scratch::new());
        self.engine.decide_decode_held(
            &facts, &pool, pools, held, None, first_seed, decode_cx, scratch,
        )
    }

    fn read(&self) -> Vec<(Phase, usize)> {
        std::mem::take(&mut *self.opened.lock().expect("the lock"))
    }
}

fn a_mask_beside_the_rows_a_canarys_side_shows(side: usize) {
    let mut sides = [None; 2];
    sides[side] = Some(1);
    let bed = Canaried::new(sides, 1);
    let [taken, left] = [true, false].map(Canaried::seed);
    let written = Constraints::default();
    let masked = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    let mut beside = [&written; 2];
    beside[side] = &masked;
    let shown = [(Phase::Prefill, 2), (Phase::Decode, 3)][side];
    let declined = |decision: &Decision| {
        let by_name = Some((ShedReason::PolicyDeclined, "written-rows"));
        (shed_of(decision), decision.trace().made_under()) == (by_name, Some(1))
    };
    let passes = |decision: &Decision, side: usize| {
        let named = [lead(decision), first_decode(decision)][side];
        named.is_some_and(|at| at != 0)
    };

    let first = bed.first(taken, beside);
    assert!(declined(&first), "{first:?}");
    assert_eq!(bed.read(), [], "no scope opens for a declined decision");
    assert!(bed.first(taken, [&written; 2]).pick().is_some());
    assert_eq!(bed.read(), [shown]);
    let first = bed.first(left, beside);
    assert!(passes(&first, side), "{first:?}");
    assert_eq!(bed.read(), []);

    let again = bed.again(taken, &masked);
    let decode = side == 1;
    assert_eq!(declined(&again), decode, "{again:?}");
    assert!(decode || passes(&again, 1), "{again:?}");
    assert_eq!(bed.read(), []);
    assert!(bed.again(taken, &written).pick().is_some());
    let opened: &[(Phase, usize)] = if decode { &[shown] } else { &[] };
    assert_eq!(bed.read(), opened);
    let again = bed.again(left, &masked);
    assert!(passes(&again, 1), "{again:?}");
    assert_eq!(bed.read(), []);
}

#[test]
fn a_canarys_prefill_side_that_shows_its_rows_declines_a_mask_beside_them() {
    a_mask_beside_the_rows_a_canarys_side_shows(0);
}

#[test]
fn a_canarys_decode_side_that_shows_its_rows_declines_a_mask_beside_them() {
    a_mask_beside_the_rows_a_canarys_side_shows(1);
}

#[test]
fn a_decode_decided_again_opens_the_scope_of_the_profile_that_decides_it() {
    let [taken, left] = [true, false].map(Canaried::seed);
    let cx = Constraints::default();
    for (shows, its_own) in [(1, taken), (0, left)] {
        let bed = Canaried::new([None, Some(1)], shows);
        for first_seed in [taken, left] {
            let again = bed.again(first_seed, &cx);
            let under = u16::from(first_seed == taken);
            assert_eq!(again.trace().profile, under, "first seed {first_seed}");
            assert!(again.pick().is_some(), "{again:?}");
            let opened: &[(Phase, usize)] = if first_seed == its_own {
                &[(Phase::Decode, 3)]
            } else {
                &[]
            };
            assert_eq!(bed.read(), opened, "profile {shows} shows its rows");
        }
    }
}

#[test]
fn a_canary_of_both_sides_opens_its_scope_a_side_the_prefills_first() {
    let bed = Canaried::new([Some(1), Some(1)], 1);
    let [taken, left] = [true, false].map(Canaried::seed);
    let cx = Constraints::default();
    let both: &[(Phase, usize)] = &[(Phase::Prefill, 2), (Phase::Decode, 3)];
    for (first_seed, first, again) in [(taken, both, &both[1..]), (left, &[][..], &[][..])] {
        let pair = bed.first(first_seed, [&cx; 2]);
        assert!(pair.pick().is_some(), "{pair:?}");
        assert_eq!(bed.read(), first, "first seed {first_seed}");
        let decode = bed.again(first_seed, &cx);
        assert!(decode.pick().is_some(), "{decode:?}");
        assert_eq!(bed.read(), again, "first seed {first_seed}");
    }
}

#[test]
fn a_decode_decided_again_reads_the_prefill_at_its_position() {
    let engine = strict_pair_engine();
    let mut prefills = classed_rows(&[1, 1, 2]);
    prefills[0].id = prefills[2].id;
    prefills[0].dp_rank = 1;
    prefills[2].dp_rank = 7;
    let decodes = classed_rows(&[1, 2]);
    let pools = PairPools::of(&prefills, &decodes);
    let decision = engine.decide_decode(
        &request(7),
        &PoolFacts::default(),
        pools,
        (prefills[2].id, 2),
        None,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let first = decision
        .pick()
        .expect("row 2's partner")
        .targets
        .first()
        .expect("a target");
    assert_eq!(decodes_of(&decision), [1]);
    assert_eq!(
        (first.id, first.position, first.dp_rank),
        (prefills[2].id, 2, 7)
    );

    let mut dup_stale = classed_rows(&[1, 3, 2, 3]);
    dup_stale[0].id = dup_stale[2].id;
    dup_stale[0].dp_rank = 3;
    dup_stale[2].dp_rank = 9;
    let pools = PairPools::of(&dup_stale, &decodes);
    let decision = engine.decide_decode(
        &request(7),
        &PoolFacts::default(),
        pools,
        (dup_stale[0].id, 3),
        None,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let first = decision
        .pick()
        .expect("row 0's partner")
        .targets
        .first()
        .expect("a target");
    assert_eq!(decodes_of(&decision), [0]);
    assert_eq!(
        (first.id, first.position, first.dp_rank),
        (dup_stale[0].id, 0, 3)
    );
}

#[test]
fn a_decode_decided_again_falls_back_when_the_prefill_position_is_stale() {
    let engine = strict_pair_engine();
    let decodes = classed_rows(&[1, 2]);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();

    let mut shifted = classed_rows(&[1, 1, 2]);
    shifted[1].id = WorkerId(90);
    shifted[2].id = WorkerId(42);
    let decision = engine.decide_decode(
        &request(7),
        &pool,
        PairPools::of(&shifted, &decodes),
        (WorkerId(42), 1),
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(decodes_of(&decision), [1]);
    assert_eq!(
        decision
            .pick()
            .expect("shifted")
            .targets
            .first()
            .expect("a target")
            .position,
        2
    );

    let mut shrunk = classed_rows(&[2]);
    shrunk[0].id = WorkerId(42);
    let decision = engine.decide_decode(
        &request(7),
        &pool,
        PairPools::of(&shrunk, &decodes),
        (WorkerId(42), 5),
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(decodes_of(&decision), [1]);
    assert_eq!(
        decision
            .pick()
            .expect("shrunk")
            .targets
            .first()
            .expect("a target")
            .position,
        0
    );

    let mut replaced = classed_rows(&[1, 1]);
    replaced[1].id = WorkerId(99);
    let decision = engine.decide_decode(
        &request(7),
        &pool,
        PairPools::of(&replaced, &decodes),
        (WorkerId(42), 1),
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(
        shed_of(&decision),
        Some((ShedReason::NoEndpoints, "prefill-gone"))
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_pair_decided_beside_a_lent_decode_turn_takes_no_turn_of_its_decodes() {
    let engine = pair_engine(round_robin_profile());
    let (prefills, mut decodes) = (classed_rows(&[1]), classed_rows(&[1; 5]));
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let (missed, others) = ([WorkerId(77)], [WorkerId(78)]);
    let leaving = |excluded| Constraints { excluded, ..cx };
    let mut scratch = Scratch::new();
    let mut decided = |cx: &Constraints<'_>, decodes: &[Candidate]| {
        let pools = PairPools::of(&prefills, decodes);
        let decision = engine.decide_pair(&facts, &pool, pools, cx, cx, &mut scratch);
        (
            first_decode(&decision).expect("a pair"),
            scratch.decode_turn(),
        )
    };
    let (first, origin) = decided(&cx, &decodes);
    let emitted = origin.expect("normal pick emits decode turn");
    assert_eq!((emitted.profile, emitted.among_first), (0, false));
    let turn = |turns: u32| (first + turns) % 5;
    let kept = DecodeTurn {
        place: first,
        profile: emitted.profile,
        partners_id: 1,
    };
    let lent = Lent::of(Some(kept), &missed);
    assert_eq!(decided(&leaving(&missed), &decodes).0, first, "its call's");
    assert_eq!(decided(&leaving(&others), &decodes).0, turn(1), "another's");
    decodes[first as usize].health.healthy = false;
    assert_ne!(
        decided(&leaving(&missed), &decodes).0,
        first,
        "filter refuses it"
    );
    decodes[first as usize].health.healthy = true;
    let none = Lent::of(None, &missed);
    assert_eq!(decided(&leaving(&missed), &decodes).0, turn(2), "later ask");
    drop((none, lent));
    let wrong_profile = DecodeTurn { profile: 9, ..kept };
    let wrong_partners = DecodeTurn {
        partners_id: 2,
        ..kept
    };
    for (bad, turns) in [(wrong_profile, 3), (wrong_partners, 4)] {
        let _lent = Lent::of(Some(bad), &missed);
        assert_eq!(decided(&leaving(&missed), &decodes).0, turn(turns));
    }
    // Liveness fallback uses Best (no RR turn), so it emits no decode turn.
    for row in &mut decodes {
        row.health.stalled = true;
    }
    let pools = PairPools::of(&prefills, &decodes);
    let lifted = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    assert_eq!(
        lifted.pick().expect("liveness pick").trace.lifted,
        LiftedVeto::Liveness
    );
    assert_eq!(scratch.decode_turn(), None, "liveness emits none");
    // Turnless decode emits no decode turn.
    for row in &mut decodes {
        row.health.stalled = false;
    }
    let all_places: Vec<u32> = (0..5).collect();
    let held = Constraints {
        places: Some(&all_places),
        ..cx
    };
    scratch.turnless([false, true]);
    let pools = PairPools::of(&prefills, &decodes);
    let _ = engine.decide_pair(&facts, &pool, pools, &cx, &held, &mut scratch);
    assert_eq!(scratch.decode_turn(), None, "turnless emits none");
    scratch.turnless([false; 2]);
}

#[cfg(feature = "in-process")]
#[test]
fn a_retained_decode_runs_configured_scorers_on_both_roads() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Counted(Arc<AtomicUsize>);
    impl Lifecycle for Counted {}
    impl Scorer for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.fetch_add(1, Ordering::Relaxed);
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let decode_profile = Profile {
        filters: vec![Box::new(NotOverloaded)],
        scorers: vec![WeightedScorer::of(
            Box::new(Counted(Arc::clone(&calls))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let prefill_profile = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![binding],
        1,
        Needs::default(),
    );
    let (mut prefills, decodes) = (classed_rows(&[1]), classed_rows(&[1; 4]));
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [WorkerId(77)];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let pools = PairPools::of(&prefills, &decodes);
    let first = first_decode(&engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch))
        .expect("a pair");
    let origin = scratch.decode_turn().expect("decode turn");
    let before_normal = calls.load(Ordering::Relaxed);
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: first,
            profile: origin.profile,
            partners_id: 1,
        }),
        &missed,
    );
    let normal =
        first_decode(&engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch))
            .expect("normal retry");
    assert_eq!(normal, first);
    assert_eq!(calls.load(Ordering::Relaxed), before_normal + 1);

    // Pair default road (all prefills overloaded): paired_decode_with also runs the scorer.
    prefills[0].health.overloaded = true;
    let pools = PairPools::of(&prefills, &decodes);
    let before_default = calls.load(Ordering::Relaxed);
    let defaulted =
        first_decode(&engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch))
            .expect("default retry");
    assert_eq!(defaulted, first);
    assert_eq!(calls.load(Ordering::Relaxed), before_default + 1);
}

#[cfg(feature = "in-process")]
#[test]
fn partner_classes_assigns_canonical_partner_ids() {
    use crate::engine::framework::pair_classes::PartnerClasses;

    let classes = PartnerClasses::number_first(
        3,
        [
            (&[0, 1, 2][..], &[][..]),
            (&[0, 1, 2][..], &[0, 1][..]),
            (&[0, 1][..], &[][..]),
        ],
    );
    let (c0, c1, c2) = (
        classes.prefills()[0],
        classes.prefills()[1],
        classes.prefills()[2],
    );
    assert_ne!(classes.partner_id(c0, false), 0);
    assert_eq!(classes.partner_id(c0, false), classes.partner_id(c1, false));
    assert_ne!(classes.partner_id(c1, true), classes.partner_id(c1, false));
    assert_eq!(classes.partner_id(c1, true), classes.partner_id(c2, false));
    assert_eq!(classes.partner_id(c0, true), 0);
    assert_eq!(classes.partner_id(0, false), 0);
}

#[cfg(feature = "in-process")]
#[test]
fn a_session_shadow_replaying_a_standing_claim_preserves_the_live_decode_turn() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    };

    #[derive(Debug)]
    struct ClaimsWhileScoring {
        armed: Arc<AtomicBool>,
        engine: Arc<OnceLock<Engine>>,
        decodes: Vec<Candidate>,
        prefills: Vec<Candidate>,
    }
    impl Lifecycle for ClaimsWhileScoring {}
    impl Scorer for ClaimsWhileScoring {
        fn name(&self) -> &'static str {
            "claims-while-scoring"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            if facts.phase == Phase::Decode && self.armed.swap(false, Ordering::Relaxed) {
                if let Some(engine) = self.engine.get() {
                    let mut other = Scratch::new();
                    let pools = PairPools::of(&self.prefills, &self.decodes);
                    let drop_others = [self.decodes[0].id, self.decodes[1].id];
                    let cx = Constraints {
                        excluded: &drop_others,
                        ..Constraints::default()
                    };
                    let _ = engine.decide_pair(
                        facts,
                        &PoolFacts::default(),
                        pools,
                        &Constraints::default(),
                        &cx,
                        &mut other,
                    );
                }
            }
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let (prefills, decodes) = (classed_rows(&[1]), classed_rows(&[1; 3]));
    let armed = Arc::new(AtomicBool::new(false));
    let shared_engine = Arc::new(OnceLock::new());
    let prefill = round_robin_profile();
    let live_decode = Profile {
        filters: vec![Box::new(NotTried)],
        scorers: vec![WeightedScorer::of(
            Box::new(ClaimsWhileScoring {
                armed: Arc::clone(&armed),
                engine: Arc::clone(&shared_engine),
                decodes: decodes.clone(),
                prefills: prefills.clone(),
            }),
            1.0,
        )],
        ..round_robin_profile()
    };
    let shadow_decode = Profile {
        filters: Vec::new(),
        picker: Box::new(Passthrough),
        ..round_robin_profile()
    };
    let binding = Binding {
        profile: 0,
        decode_profile: Some(1),
        decode_shadow: Some(2),
        sessions: Some(SessionRule {
            sides: SessionSides::Decode,
            ..SESSIONS
        }),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![prefill, live_decode, shadow_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    assert!(shared_engine.set(engine).is_ok());
    let engine = shared_engine.get().expect("engine");
    let pools = PairPools::of(&prefills, &decodes);
    let facts = RequestFacts {
        session_key: Identity::plain("k"),
        ..request(7)
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let drop_two = [decodes[2].id];
    let cx_live = Constraints {
        excluded: &drop_two,
        ..cx
    };
    let mut scratch = Scratch::new();
    armed.store(true, Ordering::Relaxed);
    let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx_live, &mut scratch);
    let before = scratch.decode_turn().expect("live decode turn");
    assert_eq!(before.profile, 1);

    let pick = live.pick().expect("live pick");
    let lends = |_| None;
    let shadow = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &cx,
            &cx_live,
            pick,
            &mut scratch,
            &lends,
        )
        .expect("shadow decision");
    assert_eq!(
        shadow
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(2)
    );
    assert_eq!(scratch.decode_turn(), Some(before));
}

#[cfg(feature = "in-process")]
#[test]
fn a_panic_during_delegated_decode_placement_restores_scratch_and_clears_partners() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicBool, Ordering},
    };

    #[derive(Debug)]
    struct PanicsOnDecode(Arc<AtomicBool>);
    impl Lifecycle for PanicsOnDecode {}
    impl Scorer for PanicsOnDecode {
        fn name(&self) -> &'static str {
            "panics-on-decode"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            assert!(
                !(facts.phase == Phase::Decode && self.0.load(Ordering::Relaxed)),
                "simulated decode scorer panic"
            );
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let armed = Arc::new(AtomicBool::new(true));
    let shared = Profile {
        scorers: vec![WeightedScorer::of(
            Box::new(PanicsOnDecode(Arc::clone(&armed))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let binding = Binding {
        profile: 0,
        decode_profile: Some(0),
        sessions: Some(SessionRule {
            sides: SessionSides::Any,
            ..SESSIONS
        }),
        ..pair_binding()
    };
    let engine = Engine::new(vec![shared], vec![binding], 1, Needs::default());
    let (prefills, decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 2]));
    let pools = PairPools::of(&prefills, &decodes);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    scratch.turnless([true, false]);
    let facts_panic = RequestFacts {
        session_key: Identity::plain("p0"),
        ..request(7)
    };
    let caught = catch_unwind(AssertUnwindSafe(|| {
        engine.decide_pair(&facts_panic, &pool, pools, &cx, &cx, &mut scratch)
    }));
    assert!(caught.is_err());
    assert_eq!(
        (scratch.single.turnless, scratch.decode.turnless),
        (true, false),
        "buffers restored on unwind"
    );
    assert_eq!(
        (scratch.single.partners, scratch.decode.partners),
        (0, 0),
        "partner markers cleared on unwind"
    );

    armed.store(false, Ordering::Relaxed);
    scratch.turnless([false, false]);
    let missed = [prefills[1].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 1,
            profile: 0,
            partners_id: 1,
        }),
        &missed,
    );
    let mut picked_prefills = Vec::new();
    for key in ["p1", "p2"] {
        let facts = RequestFacts {
            session_key: Identity::plain(key),
            ..request(7)
        };
        let decision = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
        let prefill = decision
            .pick()
            .and_then(|p| p.targets.first())
            .expect("a pair")
            .position;
        picked_prefills.push(prefill);
    }
    assert_ne!(
        picked_prefills[0], picked_prefills[1],
        "{picked_prefills:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_normal_decode_shadow_stays_in_step_on_retry_and_runs_its_scorers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Counted(Arc<AtomicUsize>);
    impl Lifecycle for Counted {}
    impl Scorer for Counted {
        fn name(&self) -> &'static str {
            "counted-shadow"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.fetch_add(1, Ordering::Relaxed);
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let shadow_decode = Profile {
        scorers: vec![WeightedScorer::of(
            Box::new(Counted(Arc::clone(&calls))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![round_robin_profile(), round_robin_profile(), shadow_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    let pools = PairPools::of(&prefills, &decodes);
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let no_ring = |_| None;

    for _ in 0..6 {
        let first = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let first_pick = first.pick().expect("first live pick");
        let live_first = first_decode(&first).expect("first live decode");
        let origin = scratch.decode_turn().expect("first decode origin");
        let shadow_first = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts,
                &pool,
                pools,
                &cx,
                &cx,
                first_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("first shadow decision");
        let shadow_first_pos = shadow_first
            .pick()
            .expect("shadow pick")
            .targets
            .first()
            .expect("target")
            .position;
        assert_eq!(shadow_first_pos, live_first);

        let before = calls.load(Ordering::Relaxed);
        let _lent = Lent::of(
            Some(DecodeTurn {
                place: live_first,
                profile: origin.profile,
                partners_id: 1,
            }),
            &missed,
        );
        let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
        let retry_pick = retry.pick().expect("retry live pick");
        assert_eq!(first_decode(&retry), Some(live_first));
        let shadow_retry = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts,
                &pool,
                pools,
                &again,
                &again,
                retry_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("retry shadow decision");
        let shadow_retry_pick = shadow_retry.pick().expect("retry shadow pick");
        assert_eq!(
            shadow_retry_pick.targets.first().expect("target").position,
            live_first
        );
        assert_eq!(shadow_retry_pick.trace.profile, 2);
        assert_eq!(shadow_retry_pick.trace.survivors, Survivors::counted(3));
        assert_eq!(calls.load(Ordering::Relaxed), before + 1);
        assert_eq!(scratch.decode_turn(), Some(origin));
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_decode_shadow_takes_a_fresh_turn_when_its_filter_drops_the_kept_decode() {
    let live_decode = Profile {
        filters: Vec::new(),
        ..round_robin_profile()
    };
    let shadow_decode = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![round_robin_profile(), live_decode, shadow_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    decodes[0].health.overloaded = true;
    let pools = PairPools::of(&prefills, &decodes);
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let no_ring = |_| None;

    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 1,
            partners_id: 1,
        }),
        &missed,
    );
    let mut shadow_picks = Vec::new();
    for _ in 0..4 {
        let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
        let retry_pick = retry.pick().expect("retry live pick");
        assert_eq!(first_decode(&retry), Some(0));
        let shadow = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts,
                &pool,
                pools,
                &again,
                &again,
                retry_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("shadow decision");
        shadow_picks.push(
            shadow
                .pick()
                .expect("shadow pick")
                .targets
                .first()
                .expect("target")
                .position,
        );
    }
    assert!(shadow_picks.iter().all(|&p| p != 0), "{shadow_picks:?}");
    assert_ne!(shadow_picks[0], shadow_picks[1], "{shadow_picks:?}");
    assert_eq!(shadow_picks[0], shadow_picks[2], "{shadow_picks:?}");
    assert_eq!(shadow_picks[1], shadow_picks[3], "{shadow_picks:?}");
}

#[cfg(feature = "in-process")]
#[test]
fn a_decode_shadow_whose_picker_does_not_keep_its_first_skips_the_lent_turn() {
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![
            round_robin_profile(),
            round_robin_profile(),
            least_requests_profile(),
        ],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for (i, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId(200 + i as u64);
    }
    decodes[0].in_flight = 10;
    decodes[1].in_flight = 10;
    decodes[2].in_flight = 0;
    let pools = PairPools::of(&prefills, &decodes);
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let no_ring = |_| None;

    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 1,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
    let retry_pick = retry.pick().expect("retry live pick");
    assert_eq!(first_decode(&retry), Some(0));
    let shadow = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &again,
            &again,
            retry_pick,
            &mut scratch,
            &no_ring,
        )
        .expect("shadow decision");
    let shadow_pick = shadow.pick().expect("shadow pick");
    assert_eq!(shadow_pick.trace.survivors, Survivors::counted(3));
    assert_eq!(shadow_pick.targets.first().expect("target").position, 2);
}

#[cfg(feature = "in-process")]
#[test]
fn a_pair_default_decode_shadow_stays_in_step_under_overload_and_respects_its_filter() {
    let prefill = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let live_decode = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let shadow_decode = Profile {
        filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![prefill, live_decode, shadow_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    let (mut prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for row in prefills.iter_mut().chain(decodes.iter_mut()) {
        row.health.overloaded = true;
    }
    let pools = PairPools::of(&prefills, &decodes);
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let no_ring = |_| None;

    for _ in 0..6 {
        let first = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        let first_pick = first.pick().expect("first live pick");
        let live_first = first_decode(&first).expect("first live decode");
        let origin = scratch.decode_turn().expect("overload decode origin");
        let shadow_first = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts,
                &pool,
                pools,
                &cx,
                &cx,
                first_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("first shadow decision");
        assert_eq!(
            shadow_first
                .pick()
                .expect("first shadow pick")
                .targets
                .first()
                .expect("target")
                .position,
            live_first
        );

        let _lent = Lent::of(
            Some(DecodeTurn {
                place: live_first,
                profile: origin.profile,
                partners_id: 1,
            }),
            &missed,
        );
        let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
        let retry_pick = retry.pick().expect("retry live pick");
        assert_eq!(first_decode(&retry), Some(live_first));
        let shadow_retry = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts,
                &pool,
                pools,
                &again,
                &again,
                retry_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("retry shadow decision");
        let shadow_retry_pick = shadow_retry.pick().expect("retry shadow pick");
        assert_eq!(
            shadow_retry_pick.targets.first().expect("target").position,
            live_first
        );
        assert_eq!(shadow_retry_pick.trace.lifted, LiftedVeto::Overload);
        assert_eq!(shadow_retry_pick.trace.profile, 2);
        assert_eq!(scratch.decode_turn(), Some(origin));
    }

    decodes[0].health.healthy = false;
    let pools = PairPools::of(&prefills, &decodes);
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 1,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
    let retry_pick = retry.pick().expect("live retry with unhealthy 0");
    assert_eq!(first_decode(&retry), Some(0));
    let shadow_drop = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &again,
            &again,
            retry_pick,
            &mut scratch,
            &no_ring,
        )
        .expect("shadow decision when hard filter drops 0");
    assert_ne!(
        shadow_drop
            .pick()
            .expect("shadow pick")
            .targets
            .first()
            .expect("target")
            .position,
        0
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_delegated_session_decode_shadow_stays_in_step_on_retry_without_overwriting_live_turn() {
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        sessions: Some(SessionRule {
            sides: SessionSides::Decode,
            ..SESSIONS
        }),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![
            round_robin_profile(),
            round_robin_profile(),
            round_robin_profile(),
        ],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    let pools = PairPools::of(&prefills, &decodes);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let no_ring = |_| None;

    for i in 0..6 {
        let key_first = format!("first-{i}");
        let facts_first = RequestFacts {
            session_key: Identity::plain(&key_first),
            ..request(7)
        };
        let first = engine.decide_pair(&facts_first, &pool, pools, &cx, &cx, &mut scratch);
        let first_pick = first.pick().expect("first live pick");
        let live_first = first_decode(&first).expect("first live decode");
        let origin = scratch.decode_turn().expect("first decode origin");
        let shadow_first = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts_first,
                &pool,
                pools,
                &cx,
                &cx,
                first_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("first shadow decision");
        assert_eq!(
            shadow_first
                .pick()
                .expect("first shadow pick")
                .targets
                .first()
                .expect("target")
                .position,
            live_first
        );

        let key_retry = format!("retry-{i}");
        let facts_retry = RequestFacts {
            session_key: Identity::plain(&key_retry),
            ..request(7)
        };
        let _lent = Lent::of(
            Some(DecodeTurn {
                place: live_first,
                profile: origin.profile,
                partners_id: 1,
            }),
            &missed,
        );
        let retry = engine.decide_pair(&facts_retry, &pool, pools, &again, &again, &mut scratch);
        let retry_pick = retry.pick().expect("retry live pick");
        assert_eq!(first_decode(&retry), Some(live_first));
        let shadow_retry = engine
            .shadow_side(
                0,
                PairSide::Decode,
                &facts_retry,
                &pool,
                pools,
                &again,
                &again,
                retry_pick,
                &mut scratch,
                &no_ring,
            )
            .expect("retry shadow decision");
        let shadow_retry_pick = shadow_retry.pick().expect("retry shadow pick");
        assert_eq!(
            shadow_retry_pick.targets.first().expect("target").position,
            live_first
        );
        assert_eq!(shadow_retry_pick.trace.profile, 2);
        assert_eq!(scratch.decode_turn(), Some(origin));
        assert_eq!((scratch.single.partners, scratch.decode.partners), (0, 0));
        assert_eq!(
            (scratch.single.kept_turn, scratch.decode.kept_turn),
            (None, None)
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_panicking_ring_lender_on_a_placed_decode_shadow_leaves_no_stale_turn_marker() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Debug)]
    struct ReadsRing;
    impl Lifecycle for ReadsRing {}
    impl Filter for ReadsRing {
        fn name(&self) -> &'static str {
            "reads-ring"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn needs(&self) -> Needs {
            Needs {
                ring: true,
                ..Needs::default()
            }
        }
    }

    let shadow_decode = Profile {
        filters: vec![Box::new(ReadsRing), Box::new(Healthy)],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        sessions: Some(SessionRule {
            sides: SessionSides::Decode,
            ..SESSIONS
        }),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![round_robin_profile(), round_robin_profile(), shadow_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for (i, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId(200 + i as u64);
    }
    let pools = PairPools::of(&prefills, &decodes);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let facts = RequestFacts {
        session_key: Identity::plain("ring-panic"),
        ..request(7)
    };
    let mut scratch = Scratch::new();
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 1,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
    let retry_pick = retry.pick().expect("retry live pick");
    let panicking_ring =
        |_: u16| -> Option<(&dyn LentRing, &[u64])> { panic!("ring lender failed") };
    let caught = catch_unwind(AssertUnwindSafe(|| {
        engine.shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &again,
            &again,
            retry_pick,
            &mut scratch,
            &panicking_ring,
        )
    }));
    assert!(caught.is_err());
    assert_eq!(
        (scratch.single.partners, scratch.decode.partners),
        (0, 0),
        "partner markers stay clear when ring lender panics"
    );
    assert_eq!(
        (scratch.single.kept_turn, scratch.decode.kept_turn),
        (None, None),
        "kept_turn markers stay clear when ring lender panics"
    );
    scratch.decode.turned = None;
    let later = RequestFacts {
        session_key: Identity::plain("after-ring-panic"),
        ..request(7)
    };
    let _ = engine.decide_decode(
        &later,
        &pool,
        pools,
        (prefills[1].id, prefills[1].position),
        None,
        &again,
        &mut scratch,
    );
    assert_eq!(scratch.decode_turn(), None);
}

#[cfg(feature = "in-process")]
#[test]
fn a_same_key_capped_decode_retry_keeps_its_lent_turn_for_live_and_shadow() {
    let rule = SessionRule {
        sides: SessionSides::Decode,
        inflight_cap: 1,
        ..SESSIONS
    };
    let binding = Binding {
        decode_profile: Some(1),
        decode_shadow: Some(2),
        sessions: Some(rule),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![
            round_robin_profile(),
            round_robin_profile(),
            round_robin_profile(),
        ],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for (i, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId(200 + i as u64);
    }
    decodes[0].session_in_flight = 1;
    let pools = PairPools::of(&prefills, &decodes);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let facts = RequestFacts {
        session_key: Identity::plain("capped-same-key"),
        ..request(7)
    };
    let decode_session = RequestFacts {
        phase: Phase::Decode,
        ..facts
    }
    .session();
    engine
        .sessions
        .lookup(decode_session, facts.now_micros, &rule);
    engine.sessions.dispatched(
        decode_session,
        SessionVerdict::Pinned,
        decodes[0].id,
        facts.now_micros,
    );

    let mut scratch = Scratch::new();
    let no_ring = |_| None;
    let first = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let first_pick = first.pick().expect("first live pick");
    assert_eq!(first_decode(&first), Some(0));
    assert_eq!(
        first_pick
            .targets
            .first()
            .unwrap()
            .pair
            .unwrap()
            .decode_verdict,
        DecodeVerdict::PINNED
    );
    let origin = scratch.decode_turn().expect("first capped respill turn");
    let shadow_first = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &cx,
            &cx,
            first_pick,
            &mut scratch,
            &no_ring,
        )
        .expect("first shadow decision");
    let shadow_first_pick = shadow_first.pick().expect("first shadow pick");
    assert_eq!(shadow_first_pick.targets.first().unwrap().position, 0);
    assert_eq!(shadow_first_pick.session_verdict, SessionVerdict::Pinned);

    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: origin.profile,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
    let retry_pick = retry.pick().expect("retry live pick");
    assert_eq!(first_decode(&retry), Some(0));
    assert_eq!(
        retry_pick
            .targets
            .first()
            .unwrap()
            .pair
            .unwrap()
            .decode_verdict,
        DecodeVerdict::PINNED
    );
    let shadow_retry = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &facts,
            &pool,
            pools,
            &again,
            &again,
            retry_pick,
            &mut scratch,
            &no_ring,
        )
        .expect("retry shadow decision");
    let shadow_retry_pick = shadow_retry.pick().expect("retry shadow pick");
    assert_eq!(shadow_retry_pick.targets.first().unwrap().position, 0);
    assert_eq!(shadow_retry_pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(shadow_retry_pick.trace.profile, 2);
    assert_eq!(scratch.decode_turn(), Some(origin));
    drop(_lent);

    let next_facts = RequestFacts {
        session_key: Identity::plain("fresh-after-capped-retry"),
        ..request(7)
    };
    let next = engine.decide_pair(&next_facts, &pool, pools, &cx, &cx, &mut scratch);
    let next_pick = next.pick().expect("next live pick");
    assert_eq!(first_decode(&next), Some(1));
    let shadow_next = engine
        .shadow_side(
            0,
            PairSide::Decode,
            &next_facts,
            &pool,
            pools,
            &cx,
            &cx,
            next_pick,
            &mut scratch,
            &no_ring,
        )
        .expect("next shadow decision");
    assert_eq!(
        shadow_next
            .pick()
            .unwrap()
            .targets
            .first()
            .unwrap()
            .position,
        1
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_hand_on_reselection_after_claim_race_does_not_reuse_a_capped_lent_turn() {
    use std::sync::Mutex;

    #[derive(Debug)]
    struct StagedClaim {
        table: Arc<SessionTable>,
        session: Session,
        owner: WorkerId,
        rule: SessionRule,
    }
    #[derive(Debug)]
    struct ClaimRace(Arc<Mutex<Option<StagedClaim>>>);
    impl Lifecycle for ClaimRace {}
    impl Scorer for ClaimRace {
        fn name(&self) -> &'static str {
            "claim-race"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            if let Some(staged) = self.0.lock().unwrap().take() {
                let pins = staged
                    .table
                    .lookup(staged.session, facts.now_micros, &staged.rule);
                let _ = staged.table.claim(
                    staged.session,
                    pins,
                    staged.owner,
                    facts.now_micros,
                    &staged.rule,
                );
            }
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let rule = SessionRule {
        sides: SessionSides::Decode,
        inflight_cap: 1,
        ..SESSIONS
    };
    let staged = Arc::new(Mutex::new(None));
    let live_decode = Profile {
        scorers: vec![WeightedScorer::of(
            Box::new(ClaimRace(Arc::clone(&staged))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        sessions: Some(rule),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![round_robin_profile(), live_decode],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1; 2]), classed_rows(&[1; 3]));
    for (i, row) in decodes.iter_mut().enumerate() {
        row.id = WorkerId(200 + i as u64);
    }
    let pools = PairPools::of(&prefills, &decodes);
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();

    let warm = RequestFacts {
        session_key: Identity::plain("warm-turn-0"),
        ..request(7)
    };
    let first = engine.decide_pair(&warm, &pool, pools, &cx, &cx, &mut scratch);
    assert_eq!(first_decode(&first), Some(0));

    decodes[0].session_in_flight = 1;
    let pools = PairPools::of(&prefills, &decodes);
    let raced = RequestFacts {
        session_key: Identity::plain("raced-key"),
        ..request(7)
    };
    let decode_session = RequestFacts {
        phase: Phase::Decode,
        ..raced
    }
    .session();
    *staged.lock().unwrap() = Some(StagedClaim {
        table: Arc::clone(&engine.sessions),
        session: decode_session,
        owner: decodes[0].id,
        rule,
    });
    let missed = [prefills[0].id];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: 0,
            profile: 1,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&raced, &pool, pools, &again, &again, &mut scratch);
    let retry_pick = retry.pick().expect("hand_on respill pick");
    assert_eq!(first_decode(&retry), Some(1));
    assert_eq!(
        retry_pick
            .targets
            .first()
            .unwrap()
            .pair
            .unwrap()
            .decode_verdict,
        DecodeVerdict::RESPILL
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_pair_decided_beside_a_lent_prefill_turn_takes_no_turn_of_its_prefills() {
    let engine = pair_engine(round_robin_profile());
    let (mut prefills, decodes) = (classed_rows(&[1; 5]), classed_rows(&[1]));
    let pool = PoolFacts {
        generation: 11,
        ..PoolFacts::default()
    };
    let (facts, cx) = (request(7), Constraints::default());
    let (missed, others) = ([WorkerId(77)], [WorkerId(78)]);
    let leaving = |excluded| Constraints { excluded, ..cx };
    let mut scratch = Scratch::new();
    let mut decided = |cx: &Constraints<'_>, prefills: &[Candidate]| {
        let pools = PairPools::of(prefills, &decodes);
        let decision = engine.decide_pair(&facts, &pool, pools, cx, cx, &mut scratch);
        let pick = decision.pick().expect("a pair");
        (
            pick.targets.first().expect("prefill").position,
            pick.trace,
            scratch.prefill_turn(),
        )
    };
    let (first, _, origin) = decided(&cx, &prefills);
    let emitted = origin.expect("normal pick emits prefill turn");
    assert_eq!(emitted.profile, 0);
    assert_ne!(emitted.set_key, 0);
    let turn = |turns: u32| (first + turns) % 5;
    let kept = KeptTurn {
        prefill: true,
        place: first,
        profile: emitted.profile,
        key: emitted.set_key,
    };
    let lent = Lent::turn(Some(kept), &missed);
    let (got, trace, _) = decided(&leaving(&missed), &prefills);
    assert_eq!(got, first, "its call's");
    assert_eq!(trace.profile, 0);
    assert_eq!(trace.seed, facts.seed);
    assert_eq!(trace.generation, pool.generation);
    assert_eq!(trace.survivors, Survivors::counted(5));
    let all_places: Vec<u32> = (0..5).collect();
    let full = Constraints {
        places: Some(&all_places),
        excluded: &missed,
        ..cx
    };
    assert_eq!(
        decided(&full, &prefills).0,
        first,
        "full places match whole"
    );
    assert_eq!(
        decided(&leaving(&others), &prefills).0,
        turn(1),
        "another's"
    );
    prefills[first as usize].health.healthy = false;
    assert_ne!(
        decided(&leaving(&missed), &prefills).0,
        first,
        "filter refuses it"
    );
    prefills[first as usize].health.healthy = true;
    let mut narrow = [first, turn(1), turn(2)];
    narrow.sort_unstable();
    let narrowed = Constraints {
        places: Some(&narrow),
        excluded: &missed,
        ..cx
    };
    let (n1, _, narrow_origin) = decided(&narrowed, &prefills);
    let (n2, _, _) = decided(&narrowed, &prefills);
    assert_ne!(narrow_origin.expect("narrow turn").set_key, emitted.set_key);
    assert_ne!(n1, n2, "whole-list lend does not pin narrowed places");
    let none = Lent::turn(None, &missed);
    assert_eq!(
        decided(&leaving(&missed), &prefills).0,
        turn(2),
        "later ask"
    );
    drop((none, lent));
    let wrong_profile = KeptTurn { profile: 9, ..kept };
    let wrong_set = KeptTurn {
        key: emitted.set_key ^ 1,
        ..kept
    };
    for (bad, turns) in [(wrong_profile, 3), (wrong_set, 4)] {
        let _lent = Lent::turn(Some(bad), &missed);
        assert_eq!(decided(&leaving(&missed), &prefills).0, turn(turns));
    }
    for row in &mut prefills {
        row.health.stalled = true;
    }
    let pools = PairPools::of(&prefills, &decodes);
    let lifted = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    assert_eq!(
        lifted.pick().expect("liveness pick").trace.lifted,
        LiftedVeto::Liveness
    );
    assert_eq!(scratch.prefill_turn(), None, "liveness emits none");
    for row in &mut prefills {
        row.health.stalled = false;
    }
    let held = Constraints {
        places: Some(&all_places),
        ..cx
    };
    scratch.turnless([true, false]);
    let pools = PairPools::of(&prefills, &decodes);
    let _ = engine.decide_pair(&facts, &pool, pools, &held, &cx, &mut scratch);
    assert_eq!(scratch.prefill_turn(), None, "turnless emits none");
    scratch.turnless([false; 2]);
}

#[cfg(feature = "in-process")]
#[test]
fn a_retained_prefill_runs_configured_scorers_on_both_roads() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Counted(Arc<AtomicUsize>);
    impl Lifecycle for Counted {}
    impl Scorer for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.fetch_add(1, Ordering::Relaxed);
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let prefill_profile = Profile {
        filters: vec![Box::new(NotOverloaded)],
        scorers: vec![WeightedScorer::of(
            Box::new(Counted(Arc::clone(&calls))),
            1.0,
        )],
        ..round_robin_profile()
    };
    let decode_profile = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let binding = Binding {
        decode_profile: Some(1),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![binding],
        1,
        Needs::default(),
    );
    let (mut prefills, decodes) = (classed_rows(&[1; 4]), classed_rows(&[1]));
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());
    let missed = [WorkerId(77)];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let mut scratch = Scratch::new();
    let pools = PairPools::of(&prefills, &decodes);
    let first = engine
        .decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch)
        .pick()
        .and_then(|p| p.targets.first())
        .expect("a pair")
        .position;
    let origin = scratch.prefill_turn().expect("prefill turn");
    let before_normal = calls.load(Ordering::Relaxed);
    let _lent = Lent::turn(
        Some(KeptTurn {
            prefill: true,
            place: first,
            profile: origin.profile,
            key: origin.set_key,
        }),
        &missed,
    );
    let normal = engine
        .decide_pair(&facts, &pool, pools, &again, &again, &mut scratch)
        .pick()
        .and_then(|p| p.targets.first())
        .expect("normal retry")
        .position;
    assert_eq!(normal, first);
    assert_eq!(calls.load(Ordering::Relaxed), before_normal + 1);

    for row in &mut prefills {
        row.health.overloaded = true;
    }
    let pools = PairPools::of(&prefills, &decodes);
    let before_default = calls.load(Ordering::Relaxed);
    let defaulted_decision = engine.decide_pair(&facts, &pool, pools, &again, &again, &mut scratch);
    let defaulted_pick = defaulted_decision.pick().expect("default retry");
    assert_eq!(
        defaulted_pick.targets.first().expect("prefill").position,
        first
    );
    assert_eq!(defaulted_pick.trace.lifted, LiftedVeto::Overload);
    assert_eq!(defaulted_pick.trace.survivors, Survivors::counted(4));
    assert_eq!(calls.load(Ordering::Relaxed), before_default + 1);
}

#[cfg(feature = "in-process")]
#[test]
fn a_non_turning_prefill_picker_records_no_prefill_turn() {
    let binding = Binding {
        decode_profile: Some(1),
        ..pair_binding()
    };
    let engine = Engine::new(
        vec![least_requests_profile(), round_robin_profile()],
        vec![binding],
        1,
        Needs::default(),
    );
    let (prefills, decodes) = (classed_rows(&[1; 3]), classed_rows(&[1; 2]));
    let (facts, pool) = (request(7), PoolFacts::default());
    let pools = PairPools::of(&prefills, &decodes);
    let places = [0_u32, 1];
    for cx in [
        Constraints::default(),
        Constraints {
            places: Some(&places),
            ..Constraints::default()
        },
    ] {
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        assert!(decision.pick().is_some());
        assert_eq!(scratch.prefill_turn(), None);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_round_robin_pair_populates_prefill_key_during_class_building() {
    let (facts, pool, cx) = (request(7), PoolFacts::default(), Constraints::default());

    let check = |engine: &Engine,
                 facts: &RequestFacts<'_>,
                 pools: PairPools<'_>,
                 cx: &Constraints<'_>,
                 label: &str| {
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(
            facts,
            &pool,
            pools,
            cx,
            &Constraints::default(),
            &mut scratch,
        );
        assert!(decision.pick().is_some(), "{label}: expected pick");
        let want_key = pair::prefill_set_key(&scratch.classes, cx.places, pools.prefills.len());
        assert_ne!(want_key, 0, "{label}: non-empty classes");
        assert_eq!(
            scratch.prefill_key, want_key,
            "{label}: prefill_key computed eagerly during class building"
        );
        let expected = scratch.prefill_turn().expect("prefill turn");
        scratch.classes.clear();
        assert_eq!(
            scratch.prefill_turn(),
            Some(expected),
            "{label}: prefill_turn must be O(1) without reading scratch.classes"
        );
        want_key
    };

    let engine = pair_engine(round_robin_profile());
    let (prefills, decodes) = (classed_rows(&[1, 2, 3, 2]), classed_rows(&[3, 1, 2, 1]));
    check(
        &engine,
        &facts,
        PairPools::of(&prefills, &decodes),
        &cx,
        "empty PairTable",
    );

    let (ends, table_classes) = table_of(&[&[1], &[1, 2], &[3]]);
    let (first_ends, first_classes) = table_of(&[&[1], &[2], &[]]);
    let (mut prefills, decodes) = (classed_rows(&[1, 2, 3]), classed_rows(&[1, 2, 3]));
    let full_key = check(
        &engine,
        &facts,
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &table_classes),
            ..PairPools::default()
        },
        &cx,
        "explicit PairTable",
    );
    let first_key = check(
        &engine,
        &facts,
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &table_classes),
            first: FirstPartners::new(&first_ends, &first_classes),
            ..PairPools::default()
        },
        &cx,
        "FirstPartners standing",
    );
    assert_ne!(first_key, full_key);

    prefills[0].health.healthy = false;
    prefills[1].health.healthy = false;
    let fallback_key = check(
        &engine,
        &facts,
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &table_classes),
            first: FirstPartners::new(&first_ends, &first_classes),
            ..PairPools::default()
        },
        &cx,
        "FirstPartners fallback",
    );
    assert_eq!(fallback_key, full_key);

    let decode_overloaded = Profile {
        filters: vec![Box::new(NotOverloaded)],
        ..round_robin_profile()
    };
    let steer_engine = Engine::new(
        vec![round_robin_profile(), decode_overloaded],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let (prefills, mut decodes) = (classed_rows(&[1, 2]), classed_rows(&[1, 2]));
    for row in &mut decodes {
        row.health.overloaded = true;
    }
    check(
        &steer_engine,
        &facts,
        PairPools::of(&prefills, &decodes),
        &cx,
        "overload-lifted class rebuild",
    );

    let session_engine = Engine::new(
        vec![round_robin_profile()],
        vec![Binding {
            sessions: Some(SessionRule {
                sides: SessionSides::Prefill,
                ..SESSIONS
            }),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let (prefills, decodes) = (classed_rows(&[1, 2, 3]), classed_rows(&[1, 2, 3]));
    let session_facts = RequestFacts {
        session_key: Identity::plain("eager-prefill-key"),
        ..facts
    };
    let places = [0_u32, 1];
    check(
        &session_engine,
        &session_facts,
        PairPools::of(&prefills, &decodes),
        &cx,
        "delegated session unrestricted",
    );
    check(
        &session_engine,
        &RequestFacts {
            session_key: Identity::plain("eager-prefill-key-places"),
            ..facts
        },
        PairPools::of(&prefills, &decodes),
        &Constraints {
            places: Some(&places),
            ..cx
        },
        "delegated session restricted",
    );
}

fn ready_classed(role: Role, base: u64, classes: &[u32]) -> Vec<Candidate> {
    classes
        .iter()
        .enumerate()
        .map(|(i, &pair_class)| Candidate {
            pair_class,
            key: (base + i as u64) as u32,
            ..Candidate::ready(i as u32, WorkerId(base + i as u64), role)
        })
        .collect()
}

#[test]
fn pair_recovery_excludes_retired_prefill_and_decoder() {
    let document =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    let engine = document.validate().expect("pair engine validates");
    let prefills = ready_classed(Role::Prefill, 100, &[1]);
    let decodes = ready_classed(Role::Decode, 200, &[1]);
    let mut scratch = Scratch::new();
    let facts = RequestFacts {
        session_key: Identity::plain("pair-retired"),
        ..request(7)
    };
    engine.on_membership(&Membership::Removed(prefills[0].id));
    let shed = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools::of(&prefills, &decodes),
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let Decision::Shed(shed) = shed else {
        panic!("retired prefill must shed, got {shed:?}");
    };
    assert_eq!(shed.reason, ShedReason::NoEndpoints);
    assert_eq!(shed.emptied_by, "consistent-hash");
    assert_eq!(
        shed.side,
        Some(PairSide::Prefill),
        "retiring the sole prefill must attribute the refusal to Prefill, not Decode"
    );

    let engine = document.validate().expect("pair engine validates");
    let mut over_prefills = ready_classed(Role::Prefill, 100, &[1]);
    over_prefills[0].health.overloaded = true;
    let mut decodes = ready_classed(Role::Decode, 200, &[1, 1]);
    decodes[1].health.overloaded = true;
    let retired_decode = decodes[0].id;
    let live_decode = decodes[1].id;
    engine.on_membership(&Membership::Removed(retired_decode));
    let decision = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools::of(&over_prefills, &decodes),
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision
        .pick()
        .unwrap_or_else(|| panic!("overloaded live pair survives, got {decision:?}"));
    let decode_ids: Vec<WorkerId> = pick
        .targets
        .iter()
        .filter_map(|t| Some(t.pair?.decode_id))
        .collect();
    assert_eq!(decode_ids, [live_decode]);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
}

#[test]
fn pair_retired_preferred_decoder_falls_back_to_healthy_and_overloaded_partners() {
    let document =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    let engine = document.validate().expect("pair engine validates");
    let prefills = ready_classed(Role::Prefill, 100, &[1]);
    let decodes = ready_classed(Role::Decode, 200, &[1, 2]);
    let (ends, classes) = table_of(&[&[1, 2]]);
    let (first_ends, first_classes) = table_of(&[&[1]]);
    let retired_preferred = decodes[0].id;
    let fallback_live = decodes[1].id;
    engine.on_membership(&Membership::Removed(retired_preferred));

    let facts = RequestFacts {
        session_key: Identity::plain("preferred-decode"),
        ..request(11)
    };
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: PairTable::new(&ends, &classes),
        first: FirstPartners::new(&first_ends, &first_classes),
        ..PairPools::default()
    };
    let mut scratch = Scratch::new();
    let initial = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let initial_pick = initial
        .pick()
        .unwrap_or_else(|| panic!("healthy fallback partner is chosen, got {initial:?}"));
    assert_eq!(
        initial_pick
            .targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_id),
        Some(fallback_live)
    );

    let again = engine.decide_decode(
        &facts,
        &PoolFacts::default(),
        pools,
        (prefills[0].id, prefills[0].position),
        None,
        &Constraints::default(),
        &mut scratch,
    );
    let again_pick = again
        .pick()
        .expect("decide_decode falls back to live partner");
    assert_eq!(
        again_pick
            .targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_id),
        Some(fallback_live)
    );

    let mut over_decodes = decodes.clone();
    over_decodes[1].health.overloaded = true;
    let over_pools = PairPools {
        decodes: &over_decodes,
        ..pools
    };
    let lifted = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        over_pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let lifted_pick = lifted.pick().expect("lifted fallback partner is chosen");
    assert_eq!(
        lifted_pick
            .targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_id),
        Some(fallback_live)
    );
    assert_eq!(lifted_pick.trace.lifted, LiftedVeto::Overload);

    let lifted_again = engine.decide_decode(
        &facts,
        &PoolFacts::default(),
        over_pools,
        (prefills[0].id, prefills[0].position),
        None,
        &Constraints::default(),
        &mut scratch,
    );
    let lifted_again_pick = lifted_again
        .pick()
        .expect("lifted decide_decode falls back");
    assert_eq!(
        lifted_again_pick
            .targets
            .first()
            .and_then(|t| t.pair)
            .map(|p| p.decode_id),
        Some(fallback_live)
    );
}

#[test]
fn pair_recovery_keeps_fence_snapshots_through_refusal_classification_and_counting() {
    use std::{
        sync::{
            atomic::{AtomicU32, Ordering},
            Arc,
        },
        time::Instant,
    };

    use crate::{
        policies::consistent_hashing::ConsistentHash,
        stages::{
            filters::{Healthy, NotOverloaded},
            pickers::Best,
            RetiredFence,
        },
    };

    #[derive(Debug)]
    struct SwapInRecovery {
        fence: Arc<RetiredFence>,
        retire: WorkerId,
        admit: WorkerId,
        calls: Arc<AtomicU32>,
    }

    impl Filter for SwapInRecovery {
        fn name(&self) -> &'static str {
            "swap-in-recovery"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if self.calls.fetch_add(1, Ordering::AcqRel) == 1 {
                self.fence.edit(true, |w| {
                    w.retire(self.retire, Instant::now());
                    w.admit(self.admit);
                });
            }
            true
        }
    }

    let mut prefills = ready_classed(Role::Prefill, 100, &[1, 2]);
    prefills[0].health.overloaded = true;
    prefills[1].health.overloaded = true;
    let decodes = ready_classed(Role::Decode, 200, &[1, 2]);

    let fence = Arc::new(RetiredFence::default());
    fence.retire(decodes[1].id, Instant::now());
    let calls = Arc::new(AtomicU32::new(0));

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(SwapInRecovery {
                fence: Arc::clone(&fence),
                retire: prefills[0].id,
                admit: decodes[1].id,
                calls: Arc::clone(&calls),
            }),
        ],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let mut engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    engine.shed_when_all_vetoed(0);

    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(
        &request(7),
        &PoolFacts::default(),
        PairPools::of(&prefills, &decodes),
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert!(
        calls.load(Ordering::Acquire) >= 2,
        "mid-recovery swap fired"
    );
    let Decision::Shed(shed) = decision else {
        panic!("AllVetoed::Shed over overloaded pair must shed, got {decision:?}");
    };
    assert_eq!(
        shed.reason,
        ShedReason::Saturated,
        "preserving recovery snapshots must report Saturated instead of NoEndpoints (emptied_by={})",
        shed.emptied_by
    );
    assert_eq!(shed.emptied_by, "not-overloaded");
}
