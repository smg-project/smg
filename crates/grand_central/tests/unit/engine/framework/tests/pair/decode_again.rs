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
        prefills[1].id,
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
        prefills[0].id,
        None,
        &cx,
        &mut scratch,
    );
    assert_eq!(first_decode(&new), Some(1));
    assert_eq!(new.trace().seed, facts.seed);
}

/// One request's two decisions over one prefill and `decodes`: the
/// pair's first, then its decode decided again, handed what `held`
/// makes of the worker and the rank the first named. `meanwhile` is
/// what happens to the decodes between the two, told that decode's
/// position. The position the first names, then those the second does.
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
    let again = engine.decide_decode(&facts, &pool, pools, target.id, held, &cx, &mut scratch);
    let again = again.pick().expect("a decode decided again");
    let again = again.targets.iter().filter_map(|target| target.pair);
    let again = again.map(|pair| pair.decode_position).collect();
    (named.decode_position, again)
}

/// A rotation is turned once a request where the decode decided again
/// is handed the decode of its first decision. Requests one at a time
/// over two decodes: the first decisions reach both evenly and each
/// second answer is its first. With none handed the call turns the
/// rotation its first decision turned: every first decision names one
/// decode, and every second the other, which then serves every request.
/// The two decodes are two workers, or one worker's two ranks: a first
/// decode is kept at its rank, and one at a rank no row holds is not.
/// A scorer beside the picker changes none of it: the picker reads no
/// score. The scorer still reads the decodes of a kept answer: behind a
/// busy first decode the idle one tops the trace.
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
        prefills[0].id,
        Some((decodes[0].id, 0)),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(first_decode(&kept), Some(0));
    assert_eq!(kept.trace().top[0].0, decodes[1].id);
}

/// The kept answer names what a pick names over the same survivors:
/// the first decode leads, and the survivors behind it follow in their
/// order, wrapping, to a pick's count. Five decodes and a request at
/// each: four decodes from the first decision's on. Where no other
/// decode stays healthy, the first is the whole answer.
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

/// A first decode that a filter refuses at the second call is not
/// kept: the picker picks among the decodes the filters keep, by one
/// turn of their rotation. Each request's first decode stops being
/// healthy behind its first decision and is healthy again behind its
/// second: both decisions still reach the three decodes evenly.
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

/// A profile whose picker reads its scores decides again, whatever it is
/// handed. Under least requests the second answer is the first while
/// nothing moved, and it follows the counts of its own instant away
/// from a first decode that is still healthy.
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

/// `passthrough` takes no turn, so it decides again whatever it is
/// handed: the first healthy decode of the list as it stands at the
/// second call, with the healthy decodes behind it in the list's order.
/// The first decode of the list is not healthy at the pair's first
/// decision, which names the second, and is healthy by the second call.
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
        WorkerId(987),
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
            // This column is only read by prefill stages.
            prefill_affinity: &held(&[0, 0]),
            ..PairPools::default()
        },
        prefills[0].id,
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
                prefills[0].id,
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
        // A decline ahead of the decode profile names none. One past it
        // names it.
        let under = (stage == "written-rows").then_some(0);
        assert_eq!(decision.trace().made_under(), under, "{stage}");
    }
    // A call whose prefill left the lists says so ahead of its mask: the
    // prefill is looked for before a constraint is read. The gateway's
    // classic router asks no decode again
    // (`model_gateway/src/routers/common/placement.rs:1227-1275`, at
    // main `c738c8d3b`).
    let left = engine.decide_decode(
        &facts,
        &PoolFacts::default(),
        pools,
        WorkerId(u64::MAX),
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

/// The partner question asks the hard filters alone: a class whose one
/// decode a retry just tried keeps its prefill, and the soft filter then
/// steps aside.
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

/// A decode decided again under a canary by a share, for a request with no
/// key. The entry that is handed the seed of the pair's first decision
/// opens the canary's stream by it, whatever seed the call's own request
/// states. The entry that is handed none draws nothing: the binding's own
/// decode profile decides. About half of the seeds fall to a share of fifty.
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
    let (pool, cx, held) = (PoolFacts::default(), Constraints::default(), prefills[0].id);
    let mut scratch = Scratch::new();
    let drawn = |seed: u64| Draw::for_stage(seed, "canary").next_u64() % 100 < 50;
    let mut taken = 0;
    for first in 0..64 {
        // The call's own request states a seed of the other side.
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

/// What a decode decision of a model reads holds the decode profile of its
/// pair's canary: that profile's needs, in the decision's reads and in the
/// model's decode row, and its word of a stage that may refuse by a report
/// of leases. So it does where a decode binding stands ahead of the
/// pair's: the pair's side carries its canary. A request of one side that
/// is asked by itself reads no canary.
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

    // The canary's decode profile alone reads the reports, and holds a
    // stage that says nothing of what it refuses by.
    let profiles = || {
        let reporting = Profile {
            filters: vec![Box::new(Counted)],
            ..least_requests_profile()
        };
        vec![least_requests_profile(), reporting]
    };
    let ahead = || Binding {
        phases: vec![Phase::Decode],
        ..single_binding()
    };
    let prefill_alone = || Binding {
        phases: vec![Phase::Prefill],
        ..pair_binding()
    };
    // The pair's binding alone, then behind a decode binding, then one
    // that covers the prefill phase alone behind that binding.
    let shapes = [
        vec![pair_binding()],
        vec![ahead(), pair_binding()],
        vec![ahead(), prefill_alone()],
    ];
    for bindings in shapes {
        let at = bindings.len() - 1;
        let mut engine = Engine::new(profiles(), bindings, 1, Needs::default());
        let reads = |engine: &Engine| {
            let (needs, _, by_reports) = engine.reads_for("m", Phase::Decode);
            let rows = engine.needs_rows();
            let row = rows.iter().find(|(_, phase, _)| *phase == Phase::Decode);
            let row = row.is_some_and(|(_, _, needs)| needs.loads);
            [needs.loads, by_reports, row]
        };
        assert_eq!(reads(&engine), [false; 3], "binding {at}");
        let sides = [None, Some(1), None];
        let canary = engine.decides_a_pairs_share(at, sides, CanaryBy::Share(50));
        assert_eq!(canary, Ok(()));
        assert_eq!(reads(&engine), [true; 3], "binding {at}");
        let at = u32::try_from(at).expect("a small place");
        assert!(engine.canary_at(at).is_none(), "a side asked by itself");
    }
}

/// A stage that opens a scope over its side's rows, as a plugin's stage
/// does. It keeps every row, and notes the phase of each scope it opens
/// with the count of the rows that scope was shown.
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

/// One pair binding over two prefills and three decodes, so the list a
/// scope is shown tells its side. The binding's own profile decides both
/// sides, and a second profile is its canary's on the sides named, by a
/// share of fifty. One of the two profiles holds [`Opens`].
struct Canaried {
    engine: Engine,
    opened: Arc<Mutex<Vec<(Phase, usize)>>>,
    prefills: Vec<Candidate>,
    decodes: Vec<Candidate>,
}

impl Canaried {
    /// The bed whose profile at `shows` holds the stage: `0` the binding's
    /// own, `1` the canary's of each side `sides` names.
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

    /// The first seed the canary's share takes, or the first it leaves.
    fn seed(taken: bool) -> u64 {
        let drawn = |seed: &u64| Draw::for_stage(*seed, "canary").next_u64() % 100 < 50;
        let seed = (0..).find(|seed| drawn(seed) == taken);
        seed.expect("a seed on each side of a share of fifty")
    }

    /// A pair's first decision under `seed`, each side put to its own
    /// constraints: the prefill's, then the decode's.
    fn first(&self, seed: u64, [cx, decode_cx]: [&Constraints<'_>; 2]) -> Decision {
        let facts = RequestFacts { seed, ..request(0) };
        let (pool, scratch) = (PoolFacts::default(), &mut Scratch::new());
        self.engine
            .decide_pair(&facts, &pool, self.pools(), cx, decode_cx, scratch)
    }

    /// The decode decided again behind the first prefill, for a pair whose
    /// first decision was made under `first_seed`.
    fn again(&self, first_seed: u64, decode_cx: &Constraints<'_>) -> Decision {
        let (pool, held) = (PoolFacts::default(), self.prefills[0].id);
        let (facts, pools, scratch) = (request(0), self.pools(), &mut Scratch::new());
        self.engine.decide_decode_held(
            &facts, &pool, pools, held, None, first_seed, decode_cx, scratch,
        )
    }

    /// The scopes opened since the last read.
    fn read(&self) -> Vec<(Phase, usize)> {
        std::mem::take(&mut *self.opened.lock().expect("the lock"))
    }
}

/// A pair its binding's canary takes is decided by the canary's profiles,
/// and the word of its rows is theirs. The canary's profile of `side`
/// shows its rows here, and no other profile does. A mask beside that
/// side's rows is declined by name under the canary's profile, before any
/// scope opens. Rows written for the decision open that profile's scope
/// once, over its own side's list. A pair the canary leaves is decided by
/// the binding's own profile: it reads the mask beside the rows, and no
/// scope opens. The decode decided again asks the decode side alone: it
/// declines so where the canary's decode profile shows its rows, and
/// reads the mask where the canary's prefill profile does.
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
    // Whether the decision's pair passes over the first row of the side,
    // the masked one.
    let passes = |decision: &Decision, side: usize| {
        let named = [lead(decision), first_decode(decision)][side];
        named.is_some_and(|at| at != 0)
    };

    // The pair's first decision, for a pair the canary takes.
    let first = bed.first(taken, beside);
    assert!(declined(&first), "{first:?}");
    assert_eq!(bed.read(), [], "no scope opens for a declined decision");
    assert!(bed.first(taken, [&written; 2]).pick().is_some());
    assert_eq!(bed.read(), [shown]);
    // For a pair the canary leaves.
    let first = bed.first(left, beside);
    assert!(passes(&first, side), "{first:?}");
    assert_eq!(bed.read(), []);

    // The decode decided again, for a pair the canary took.
    let again = bed.again(taken, &masked);
    let decode = side == 1;
    assert_eq!(declined(&again), decode, "{again:?}");
    assert!(decode || passes(&again, 1), "{again:?}");
    assert_eq!(bed.read(), []);
    assert!(bed.again(taken, &written).pick().is_some());
    let opened: &[(Phase, usize)] = if decode { &[shown] } else { &[] };
    assert_eq!(bed.read(), opened);
    // For a pair the canary left.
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

/// A decode decided again opens the scope of the profile that decides it,
/// once, over the decodes, and the scope of no other. Under a canary whose
/// decode profile shows its rows, that is the decode of a pair the canary
/// took, and of no pair it left. Turned round, the binding's own profile
/// shows its rows and the canary's shows none: the decode of a pair the
/// canary left opens the scope, and that of a pair it took opens none.
#[test]
fn a_decode_decided_again_opens_the_scope_of_the_profile_that_decides_it() {
    let [taken, left] = [true, false].map(Canaried::seed);
    let cx = Constraints::default();
    // The profile that shows its rows, and the pair whose decode it decides.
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

/// A canary that names both sides by one profile that shows its rows opens
/// that profile's scope a side for a pair it takes: over the prefills, then
/// over the decodes, once each. The decode decided again opens the scope
/// over the decodes alone. A pair the canary leaves opens none.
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
