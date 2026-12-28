use super::*;

#[test]
fn a_pairs_trace_is_its_prefills() {
    let engine = Engine::new(
        vec![least_requests_profile(), least_requests_profile()],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decision = decide_pair(&engine, &paired(3), &paired(2));
    let pick = decision.pick().expect("a pair");
    assert_eq!(pick.trace.profile, 0);
    assert_eq!(pick.trace.survivors.get(), Some(3));
    assert!(!pick.targets.is_empty());
    assert!(pick.targets.iter().all(|target| target.pair.is_some()));
    assert_eq!(pick.session_verdict, SessionVerdict::None);
}

fn decide_pair_with(
    engine: &Engine,
    prefills: &[Candidate],
    decodes: &[Candidate],
    scratch: &mut Scratch,
) -> Decision {
    decide_pair_at(engine, prefills, decodes, [None; 2], scratch)
}

fn decide_pair_at(
    engine: &Engine,
    prefills: &[Candidate],
    decodes: &[Candidate],
    places: [Option<&[u32]>; 2],
    scratch: &mut Scratch,
) -> Decision {
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pools = PairPools {
        prefills,
        decodes,
        ..PairPools::default()
    };
    let [prefill_cx, decode_cx] = places.map(|places| Constraints {
        places,
        ..Constraints::default()
    });
    let pool = PoolFacts::default();
    engine.decide_pair(&facts, &pool, pools, &prefill_cx, &decode_cx, scratch)
}

fn pair_row(position: u32, class: u32, over: bool, down: bool) -> Candidate {
    let mut row = candidate(position, 0);
    row.pair_class = class;
    row.health.overloaded = over;
    row.health.healthy = !down;
    row
}

#[test]
fn a_pairs_decision_says_the_list_it_sheds_over() {
    let steering = || {
        Engine::new(
            vec![strict_profile()],
            vec![pair_binding()],
            1,
            Needs::default(),
        )
    };
    let shedding = || {
        let mut engine = steering();
        engine.shed_when_all_vetoed(0);
        engine
    };
    let saturated = Some((ShedReason::Saturated, "not-overloaded"));
    let partnered = Some((ShedReason::NoEndpoints, PARTNERED));
    let prefills = [pair_row(0, 7, true, false)];
    let decodes = [pair_row(0, 7, false, true)];
    for (engine, shed, over) in [
        (shedding(), saturated, Some(ShedOver::Prefills)),
        (steering(), partnered, None),
    ] {
        let mut scratch = Scratch::new();
        let decision = decide_pair_with(&engine, &prefills, &decodes, &mut scratch);
        assert_eq!(shed_of(&decision), shed, "the prefills");
        assert_eq!(scratch.shed_over(), over, "the prefills");
    }
    let prefills = [pair_row(0, 7, false, false)];
    let decodes = [pair_row(0, 7, true, false), pair_row(1, 7, true, false)];
    let mut scratch = Scratch::new();
    let decision = decide_pair_with(&shedding(), &prefills, &decodes, &mut scratch);
    assert_eq!(shed_of(&decision), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes), "the decodes");
    // The prefill's partner is over its thresholds beside an idle decode of a class no prefill
    // pairs with: the decode list is not wholly over them, so the shed names `partnered`.
    let decodes = [pair_row(0, 7, true, false), pair_row(1, 9, false, false)];
    for engine in [shedding(), steering()] {
        let mut scratch = Scratch::new();
        let decision = decide_pair_with(&engine, &prefills, &decodes, &mut scratch);
        assert_eq!(shed_of(&decision), partnered, "an idle decode apart");
        assert_eq!(scratch.shed_over(), None, "an idle decode apart");
    }
}

#[test]
fn a_pairs_decision_sheds_as_saturated_by_the_gateways_own_count() {
    let mut engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    engine.shed_when_all_vetoed(0);
    let doubted = |mut row: Candidate| {
        row.health.stalled = true;
        row
    };
    let said = |prefills: &[Candidate], decodes: &[Candidate]| {
        let mut scratch = Scratch::new();
        let decision = decide_pair_with(&engine, prefills, decodes, &mut scratch);
        (shed_of(&decision), scratch.shed_over())
    };
    let saturated = |over| (Some((ShedReason::Saturated, "not-overloaded")), Some(over));
    let doubt = (Some((ShedReason::NoEndpoints, "healthy")), None);
    let open = pair_row(0, 7, false, false);
    let over = pair_row(0, 7, true, false);
    let down = pair_row(0, 7, false, true);
    let idle = doubted(pair_row(1, 9, false, false));
    assert_eq!(
        said(&[open], &[over, idle]),
        doubt,
        "a decode under a doubt"
    );
    let busy = doubted(pair_row(1, 9, true, false));
    assert_eq!(said(&[open], &[over, busy]), saturated(ShedOver::Decodes));
    let idle = doubted(pair_row(1, 7, false, false));
    assert_eq!(
        said(&[over, idle], &[down]),
        doubt,
        "a prefill under a doubt"
    );
    let busy = doubted(pair_row(1, 7, true, false));
    assert_eq!(said(&[over, busy], &[down]), saturated(ShedOver::Prefills));
    let alone = pair_row(1, 9, true, false);
    assert_eq!(
        said(&[down, alone], &[open]),
        doubt,
        "a prefill with no decode"
    );
    assert_eq!(said(&[over, alone], &[open]), saturated(ShedOver::Prefills));
}

#[test]
fn a_pairs_decision_counts_a_list_at_the_requests_places() {
    let mut engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    engine.shed_when_all_vetoed(0);
    let said = |prefills: &[Candidate], decodes: &[Candidate], places: [Option<&[u32]>; 2]| {
        let mut scratch = Scratch::new();
        let decision = decide_pair_at(&engine, prefills, decodes, places, &mut scratch);
        (shed_of(&decision), scratch.shed_over())
    };
    let saturated = Some((ShedReason::Saturated, "not-overloaded"));
    let (open, over) = (pair_row(0, 7, false, false), pair_row(0, 7, true, false));
    let second = pair_row(1, 7, false, false);
    let first: &[u32] = &[0];
    assert_eq!(
        said(&[over, second], &[open], [Some(first), None]),
        (saturated, Some(ShedOver::Prefills))
    );
    assert_eq!(
        said(&[open], &[over, second], [None, Some(first)]),
        (saturated, Some(ShedOver::Decodes))
    );
    assert_eq!(said(&[over, second], &[open], [None; 2]), (None, None));
    assert_eq!(said(&[open], &[over, second], [None; 2]), (None, None));
}

#[test]
fn a_pairs_decision_behind_a_part_asks_no_question_of_its_shed() {
    let engine = |sheds: bool| {
        let (profiles, bindings) = (vec![strict_profile()], vec![pair_binding()]);
        let mut engine = Engine::new(profiles, bindings, 1, Needs::default());
        if sheds {
            engine.shed_when_all_vetoed(0);
        }
        engine
    };
    let (sheds, steers) = (engine(true), engine(false));
    let said_by = |engine: &Engine, prefills: &[Candidate], decodes: &[Candidate], part: bool| {
        let facts = RequestFacts {
            model: "m",
            ..RequestFacts::default()
        };
        let pools = PairPools {
            prefills,
            decodes,
            part,
            ..PairPools::default()
        };
        let (cx, pool) = (Constraints::default(), PoolFacts::default());
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
        (shed_of(&decision), scratch.shed_over())
    };
    let said = |prefills: &[Candidate], decodes: &[Candidate], part: bool| {
        said_by(&sheds, prefills, decodes, part)
    };
    let saturated = Some((ShedReason::Saturated, "not-overloaded"));
    let doubt = Some((ShedReason::NoEndpoints, "healthy"));
    let open = pair_row(0, 7, false, false);
    let decodes = [pair_row(0, 7, false, true), pair_row(1, 9, true, false)];
    assert_eq!(
        said(&[open], &decodes, false),
        (saturated, Some(ShedOver::Decodes))
    );
    assert_eq!(said(&[open], &decodes, true), (doubt, None), "no question");
    let mut idle = pair_row(1, 9, false, false);
    idle.health.stalled = true;
    let decodes = [pair_row(0, 7, true, false), idle];
    assert_eq!(said(&[open], &decodes, false), (doubt, None));
    assert_eq!(
        said(&[open], &decodes, true),
        (saturated, None),
        "the pass's word"
    );
    let decodes = [pair_row(0, 7, true, false), pair_row(1, 9, true, false)];
    assert_eq!(
        said(&[open], &decodes, true),
        (saturated, Some(ShedOver::Decodes))
    );
    let over = pair_row(0, 7, true, false);
    assert_eq!(
        said(&[over], &[open], true),
        (saturated, Some(ShedOver::Prefills))
    );
    let alone = pair_row(0, 9, true, false);
    assert_eq!(said(&[alone], &[open], true), (saturated, None));
    let down = [pair_row(0, 7, false, true)];
    let apart = Some((ShedReason::NoEndpoints, "partnered"));
    let mut stalled = over;
    stalled.health.stalled = true;
    let prefills = [stalled, pair_row(1, 7, true, false)];
    for part in [false, true] {
        assert_eq!(said_by(&steers, &[over], &down, part), (apart, None));
        assert_eq!(
            said_by(&steers, &prefills, &down, part),
            (if part { apart } else { doubt }, None),
            "only a whole-pool count consults the first ready prefill"
        );
        assert_eq!(
            said(&[over], &down, part),
            (saturated, Some(ShedOver::Prefills))
        );
    }
}

#[test]
fn a_pairs_decision_takes_back_the_word_of_the_one_before() {
    let mut engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    engine.shed_when_all_vetoed(0);
    let over = [pair_row(0, 7, true, false)];
    let open = [pair_row(0, 7, false, false)];
    let down = [pair_row(0, 7, false, true)];
    let mut scratch = Scratch::new();
    let shed_over_the_prefills = |scratch: &mut Scratch| {
        let decision = decide_pair_with(&engine, &over, &open, scratch);
        assert_eq!(
            scratch.shed_over(),
            Some(ShedOver::Prefills),
            "{decision:?}"
        );
    };
    shed_over_the_prefills(&mut scratch);
    let decision = decide_pair_with(&engine, &open, &open, &mut scratch);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(scratch.shed_over(), None, "behind a pick");
    shed_over_the_prefills(&mut scratch);
    let decision = decide_pair_with(&engine, &down, &open, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        Some((ShedReason::NoEndpoints, "healthy"))
    );
    assert_eq!(scratch.shed_over(), None, "behind another shed");
    shed_over_the_prefills(&mut scratch);
    let unbound = Engine::new(vec![strict_profile()], vec![], 1, Needs::default());
    let decision = decide_pair_with(&unbound, &over, &open, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        Some((ShedReason::PolicyDeclined, "binding"))
    );
    assert_eq!(scratch.shed_over(), None, "behind a decline");
}

fn side_of(decision: &Decision) -> Option<PairSide> {
    match decision {
        Decision::Shed(shed) => shed.side,
        other => panic!("not shed: {other:?}"),
    }
}

#[test]
fn a_pairs_refusal_names_the_side_it_is_for() {
    let steering = strict_pair_engine();
    let mut shedding = strict_pair_engine();
    shedding.shed_when_all_vetoed(0);
    let open = pair_row(0, 7, false, false);
    let over = pair_row(0, 7, true, false);
    let down = pair_row(0, 7, false, true);
    let apart = pair_row(0, 9, false, false);
    let names = |decision: &Decision| {
        let stage = shed_of(decision).map(|(_, stage)| stage);
        (stage, side_of(decision))
    };
    let said = |engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]| {
        names(&decide_pair(engine, prefills, decodes))
    };
    let (prefill, decode) = (Some(PairSide::Prefill), Some(PairSide::Decode));
    assert_eq!(said(&steering, &[], &[open]), (Some("none"), prefill));
    assert_eq!(
        said(&steering, &[down], &[open]),
        (Some("healthy"), prefill)
    );
    let unpartnered = Some("partnered");
    assert_eq!(said(&steering, &[over], &[down]), (unpartnered, prefill));
    let vetoed = Some("not-overloaded");
    assert_eq!(said(&shedding, &[over], &[open]), (vetoed, prefill));
    assert_eq!(
        said(&steering, &[down], &[down]),
        (Some("healthy"), prefill)
    );
    assert_eq!(said(&steering, &[open], &[apart]), (unpartnered, decode));
    assert_eq!(said(&steering, &[open], &[]), (unpartnered, decode));
    let classless = pair_row(0, 0, false, false);
    assert_eq!(
        said(&steering, &[classless], &[open]),
        (unpartnered, decode)
    );
    assert_eq!(said(&steering, &[open], &[down]), (Some("healthy"), decode));
    assert_eq!(said(&shedding, &[open], &[over]), (vetoed, decode));
    let declining = Profile {
        name: "decode".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![],
        picker: Box::new(RefusesClass(7)),
    };
    let binding = Binding {
        decode_profile: Some(1),
        ..pair_binding()
    };
    let profiles = vec![strict_profile(), declining];
    let declined = Engine::new(profiles, vec![binding], 1, Needs::default());
    assert_eq!(
        said(&declined, &[open], &[open]),
        (Some("refuses-class"), decode)
    );
    let unbound = Engine::new(vec![strict_profile()], vec![], 1, Needs::default());
    assert_eq!(said(&unbound, &[open], &[open]), (Some("binding"), None));
    let (pool, free) = (PoolFacts::default(), Constraints::default());
    let alone =
        unbound.decide_over_an_empty_list(&request(7), &pool, true, &free, &mut Scratch::new());
    assert_eq!(names(&alone), (Some("binding"), None));

    let again = |prefills: &[Candidate], decodes: &[Candidate], held: (WorkerId, u32)| {
        let pools = PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let mut scratch = Scratch::new();
        names(&steering.decide_decode(&request(7), &pool, pools, held, None, &cx, &mut scratch))
    };
    let gone = WorkerId(open.id.0 + 1);
    assert_eq!(
        again(&[open], &[open], (gone, 0)),
        (Some("prefill-gone"), prefill)
    );
    assert_eq!(
        again(&[open], &[down], (open.id, open.position)),
        (Some("healthy"), decode)
    );
}

#[test]
fn a_pairs_refusal_names_the_side_of_the_list_its_decision_says() {
    let steering = strict_pair_engine();
    let mut shedding = strict_pair_engine();
    shedding.shed_when_all_vetoed(0);
    let said = |engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]| {
        let mut scratch = Scratch::new();
        let decision = decide_pair_with(engine, prefills, decodes, &mut scratch);
        (side_of(&decision), scratch.shed_over())
    };
    let open = pair_row(0, 7, false, false);
    let over = pair_row(0, 7, true, false);
    let down = pair_row(0, 7, false, true);
    let (prefill, decode) = (Some(PairSide::Prefill), Some(PairSide::Decode));
    let prefills = Some(ShedOver::Prefills);
    assert_eq!(said(&shedding, &[over], &[down]), (prefill, prefills));
    let decodes = Some(ShedOver::Decodes);
    assert_eq!(said(&shedding, &[open], &[over]), (decode, decodes));
    assert_eq!(said(&steering, &[over], &[down]), (prefill, None));
    let idle = pair_row(1, 9, false, false);
    assert_eq!(said(&shedding, &[open], &[over, idle]), (decode, None));
    assert_eq!(said(&shedding, &[down], &[open]), (prefill, None));
    assert_eq!(said(&shedding, &[open], &[down]), (decode, None));
}

#[test]
fn a_pairs_refusal_where_nothing_pairs_is_made_for_the_decode_side() {
    let steering = strict_pair_engine();
    let mut shedding = strict_pair_engine();
    shedding.shed_when_all_vetoed(0);
    let open = pair_row(0, 7, false, false);
    let over = pair_row(0, 7, true, false);
    let down = pair_row(0, 7, false, true);
    let apart = pair_row(0, 9, false, false);
    let classless = pair_row(1, 0, false, false);
    let said = |engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]| {
        let decision = decide_pair(engine, prefills, decodes);
        let stage = shed_of(&decision).map(|(_, stage)| stage);
        (stage, side_of(&decision))
    };
    let (prefill, decode) = (Some(PairSide::Prefill), Some(PairSide::Decode));
    let (unpartnered, unhealthy) = (Some("partnered"), Some("healthy"));
    for engine in [&steering, &shedding] {
        assert_eq!(said(engine, &[], &[]), (Some("none"), prefill));
        assert_eq!(said(engine, &[], &[apart]), (Some("none"), prefill));
        assert_eq!(said(engine, &[down], &[]), (unhealthy, decode));
        assert_eq!(said(engine, &[open], &[apart]), (unpartnered, decode));
        assert_eq!(said(engine, &[down], &[apart]), (unhealthy, decode));
        assert_eq!(said(engine, &[over], &[apart]), (unpartnered, decode));
        let beside = [down, classless];
        assert_eq!(said(engine, &beside, &[open]), (unpartnered, prefill));
    }
    let vetoed = Some("not-overloaded");
    let beside = [over, classless];
    assert_eq!(said(&shedding, &beside, &[open]), (vetoed, prefill));
}

#[test]
fn a_prefill_whose_partners_fail_the_decode_filters_is_dropped_as_unpartnered() {
    // The decode side never runs for a prefill without a kept partner: the shed names the decode
    // stage that dropped the partners, or `partnered` when no decode has the prefill's class.
    let engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 0)];
    prefills[0].pair_class = 7;
    let mut decodes = [candidate(0, 0)];
    decodes[0].pair_class = 7;
    decodes[0].health.healthy = false;
    match decide_pair(&engine, &prefills, &decodes) {
        Decision::Shed(shed) => {
            assert_eq!(
                shed.emptied_by, "healthy",
                "the decode stage that dropped the partner"
            );
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
        }
        other => panic!("an unroutable partner answered {other:?}"),
    }
    decodes[0].health.healthy = true;
    decodes[0].pair_class = 8;
    match decide_pair(&engine, &prefills, &decodes) {
        Decision::Shed(shed) => {
            assert_eq!(shed.emptied_by, "partnered", "no decode of the class");
        }
        other => panic!("an empty class answered {other:?}"),
    }
}

#[test]
fn a_pair_with_no_decode_at_all_is_dropped_as_unpartnered() {
    // An empty decode pool is a class with no decode for every prefill: the prefill's own
    // "partnered" shed stands, where the decode side's filter alone would name "none".
    let engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 0)];
    prefills[0].pair_class = 7;
    match decide_pair(&engine, &prefills, &[]) {
        Decision::Shed(shed) => {
            assert_eq!(shed.emptied_by, "partnered", "no decode of any class");
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
        }
        other => panic!("an empty decode pool answered {other:?}"),
    }
}

#[test]
fn a_pair_that_exists_is_found_past_the_prefill_pickers_targets() {
    let engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 0); 5];
    for (i, p) in prefills.iter_mut().enumerate() {
        p.position = i as u32;
        p.id = WorkerId(100 + i as u64);
        p.pair_class = i as u32;
    }
    let mut decodes = [candidate(0, 0)];
    decodes[0].pair_class = 4;
    for seed in 0..20u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("the partnered prefill is found");
        assert_eq!(
            pick.targets.first().map(|t| t.position),
            Some(4),
            "seed {seed}"
        );
    }
    decodes[0].health.healthy = false;
    match decide_pair(&engine, &prefills, &decodes) {
        Decision::Shed(shed) => {
            assert_eq!(
                shed.emptied_by, "healthy",
                "the decode stage that left no partner"
            );
        }
        other => panic!("a pool without a partnered prefill answered {other:?}"),
    }
}

#[test]
fn a_single_binding_declines_a_pair_decision() {
    let prefills = [candidate(0, 0)];
    let decodes = [candidate(0, 0)];
    match decide_pair(&strict_engine(), &prefills, &decodes) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::PolicyDeclined);
            assert_eq!(shed.emptied_by, "binding");
            assert_eq!(shed.trace.survivors.get(), Some(0), "no pool was read");
            assert_eq!(shed.trace.made_under(), None);
        }
        other => panic!("a single binding answered a pair with {other:?}"),
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "a row's position is its index")
)]
fn a_misplaced_prefill_stops_a_debug_build_and_costs_a_release_build_its_target() {
    // No hosted job builds with debug assertions off: run this by hand when the pair entry changes.
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let mut decodes = [candidate(0, 0)];
    decodes[0].pair_class = 7;
    let mut prefills = [candidate(0, 9), candidate(1, 0)];
    prefills[0].pair_class = 7;
    prefills[1].position = 5;
    prefills[1].pair_class = 7;
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(
        lead(&decision),
        Some(0),
        "the alternate leads where the misplaced prefill lost its turn: {decision:?}"
    );
    prefills[0].pair_class = 0;
    match decide_pair(&engine, &prefills, &decodes) {
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "partners"),
        other => panic!("a misplaced prefill answered {other:?}"),
    }
}

#[test]
fn class_zero_is_outside_any_pairing_on_either_side() {
    let engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let prefills = [candidate(0, 0)];
    let decodes = [candidate(0, 0)];
    match decide_pair(&engine, &prefills, &decodes) {
        Decision::Shed(shed) => {
            assert_eq!(shed.emptied_by, "partnered");
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
        }
        other => panic!("two class-0 rows answered {other:?}"),
    }
    let mut classed = [candidate(0, 0)];
    classed[0].pair_class = 7;
    match decide_pair(&engine, &classed, &decodes) {
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "partnered"),
        other => panic!("a class-0 decode partnered {other:?}"),
    }
}

#[test]
fn a_class_zero_prefill_is_passed_over_for_a_classed_one() {
    let engine = Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 0), candidate(1, 0)];
    prefills[1].pair_class = 7;
    let mut decodes = [candidate(0, 0), candidate(1, 0)];
    decodes[1].pair_class = 7;
    for seed in 0..20u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("the classed prefill pairs");
        let first = pick.targets.first().expect("a target");
        assert_eq!(first.position, 1, "seed {seed}");
        assert_eq!(
            first.pair.map(|p| p.decode_position),
            Some(1),
            "seed {seed}"
        );
        assert_eq!(pick.targets.len(), 1, "the class-0 decode is no alternate");
    }
}

#[test]
fn a_pairs_decode_profile_is_a_needs_row_of_the_pairs_glob() {
    #[derive(Debug)]
    struct Fed;

    impl Filter for Fed {
        fn name(&self) -> &'static str {
            "fed"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            Needs {
                loads: true,
                ..Needs::default()
            }
        }
    }

    let quiet = least_requests_profile();
    let fed = Profile {
        filters: vec![Box::new(Fed)],
        ..least_requests_profile()
    };
    let decode = fed.needs();
    assert_eq!(quiet.needs(), Needs::default());
    assert!(decode.loads);
    let engine = Engine::new(
        vec![quiet, fed],
        vec![Binding {
            model: "pd/*".into(),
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
    assert_eq!(engine.needs_for("pd/x", Phase::Decode), decode);
    assert_eq!(engine.needs_rows(), [("pd/*", Phase::Decode, decode)]);
    let fed = Profile {
        filters: vec![Box::new(Fed)],
        ..least_requests_profile()
    };
    let engine = Engine::new(
        vec![least_requests_profile(), fed],
        vec![Binding {
            model: "pd/*".into(),
            plan: Plan::Epd { encode: 1 },
            profile: 0,
            decode_profile: Some(0),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let encode = decode;
    assert_eq!(engine.needs_for("pd/x", Phase::Encode), encode);
    assert_eq!(engine.needs_for_phase(Phase::Encode), encode);
    assert_eq!(engine.needs_for("pd/x", Phase::Decode), Needs::default());
    assert_eq!(engine.needs_rows(), [("pd/*", Phase::Encode, encode)]);
}

#[test]
fn the_pair_plan_pairs_the_prefill_with_a_decode_of_its_class() {
    let engine = Engine::new(
        vec![Profile {
            name: "least".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        }],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(0),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 2), candidate(1, 0)];
    prefills[0].pair_class = 1;
    prefills[1].pair_class = 2;
    let mut decodes = [candidate(0, 0), candidate(1, 7), candidate(2, 1)];
    decodes[0].pair_class = 1;
    decodes[1].pair_class = 2;
    decodes[2].pair_class = 2;
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("a pair");
    let first = pick.targets.first().expect("a target");
    assert_eq!(first.position, 1, "the idle prefill");
    assert_eq!(
        first.pair.map(|p| p.decode_position),
        Some(2),
        "its least-loaded partner"
    );
    assert_eq!(
        pick.targets.len(),
        2,
        "the alternate decode of the same prefill"
    );
    assert_eq!(
        pick.targets.as_slice()[1].pair.map(|p| p.decode_position),
        Some(1)
    );
}

#[test]
fn the_decode_picker_does_not_replay_the_prefill_pickers_draws() {
    let engine = PolicySpec::pair_presets("random", "random")
        .expect("the pair spec")
        .validate()
        .expect("the engine");
    let mut prefills = [candidate(0, 0); 4];
    for (i, p) in prefills.iter_mut().enumerate() {
        p.position = i as u32;
        p.id = WorkerId(100 + i as u64);
        p.pair_class = i as u32 + 1;
        p.has_capacity = true;
    }
    let mut decodes = [candidate(0, 0); 16];
    for (i, d) in decodes.iter_mut().enumerate() {
        d.position = i as u32;
        d.id = WorkerId(200 + i as u64);
        d.pair_class = i as u32 / 4 + 1;
        d.has_room = true;
    }
    let mut picked = [0u32; 16];
    for seed in 0..4096u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let mut scratch = Scratch::new();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("a pair");
        let first = pick.targets.first().expect("a target");
        let decode = first.pair.expect("a decode").decode_position as usize;
        assert_eq!(
            decodes[decode].pair_class, prefills[first.position as usize].pair_class,
            "seed {seed}: the decode is of the prefill's class"
        );
        picked[decode] += 1;
    }
    let idle: Vec<usize> = picked
        .iter()
        .enumerate()
        .filter(|(_, &n)| n == 0)
        .map(|(i, _)| i)
        .collect();
    assert!(
        idle.is_empty(),
        "decodes never picked over 4096 seeds: {idle:?}"
    );
}

#[test]
fn a_prefill_without_partners_is_passed_over_for_the_next() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(0),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let mut prefills = [candidate(0, 0), candidate(1, 5)];
    prefills[0].pair_class = 7;
    prefills[1].pair_class = 8;
    let mut decodes = [candidate(0, 0)];
    decodes[0].pair_class = 8;
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("the busier prefill still pairs");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
}

#[test]
fn a_prefill_the_picker_passed_over_still_pairs_when_the_one_compared_cannot() {
    let mut prefills = [candidate(0, 0), candidate(1, 5)];
    prefills[0].pair_class = 7;
    prefills[1].pair_class = 8;
    let mut decodes = [candidate(0, 0), candidate(1, 0)];
    decodes[0].pair_class = 7;
    decodes[1].pair_class = 8;
    let pickers: [fn() -> Box<dyn Picker>; 3] = [
        || Box::new(CountFirst),
        || Box::new(PowerOfTwo),
        || Box::new(PowerOfTwoCountFirst),
    ];
    for (picker, overloaded) in pickers.into_iter().flat_map(|p| [(p, false), (p, true)]) {
        for prefill in &mut prefills {
            prefill.health.overloaded = overloaded;
        }
        let picker = picker();
        let name = picker.name();
        let engine = Engine::new(
            vec![
                Profile {
                    name: "prefill".into(),
                    filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
                    scorers: vec![WeightedScorer {
                        scorer: Box::new(LeastRequests),
                        weight: 1.0,
                    }],
                    picker,
                },
                Profile {
                    name: "decode".into(),
                    filters: vec![Box::new(Healthy)],
                    scorers: vec![],
                    picker: Box::new(RefusesClass(7)),
                },
            ],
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
        for seed in 0..32u64 {
            let facts = RequestFacts {
                model: "m",
                seed,
                ..RequestFacts::default()
            };
            let decision = engine.decide_pair(
                &facts,
                &PoolFacts::default(),
                PairPools {
                    prefills: &prefills,
                    decodes: &decodes,
                    ..PairPools::default()
                },
                &Constraints::default(),
                &Constraints::default(),
                &mut Scratch::new(),
            );
            let Some(pick) = decision.pick() else {
                panic!("{name}, seed {seed}, overloaded {overloaded}: no pair in {decision:?}")
            };
            let first = pick.targets.first().expect("a target");
            assert_eq!(
                (first.position, first.pair.map(|pair| pair.decode_position)),
                (1, Some(1)),
                "{name}, seed {seed}"
            );
        }
    }
}

#[test]
fn a_passed_over_prefill_pairs_with_every_decode_of_its_class() {
    #[derive(Debug)]
    struct RandomUnlessClass(u32);
    impl Lifecycle for RandomUnlessClass {}
    impl Picker for RandomUnlessClass {
        fn name(&self) -> &'static str {
            "random-unless-class"
        }
        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            let first = kept.first().map(|&row| candidates[row as usize].pair_class);
            if first != Some(self.0) {
                Random.pick(facts, candidates, kept, scores, band, out);
            }
        }
    }
    let mut prefills = [candidate(0, 0), candidate(1, 5), candidate(2, 5)];
    for (prefill, class) in prefills.iter_mut().zip([7, 8, 9]) {
        prefill.pair_class = class;
    }
    let mut decodes = [
        candidate(0, 0),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
        candidate(4, 0),
    ];
    for (decode, class) in decodes.iter_mut().zip([7, 8, 8, 9, 9]) {
        decode.pair_class = class;
    }
    let engine = Engine::new(
        vec![
            Profile {
                name: "prefill".into(),
                filters: vec![Box::new(Healthy)],
                scorers: vec![WeightedScorer {
                    scorer: Box::new(LeastRequests),
                    weight: 1.0,
                }],
                picker: Box::new(CountFirst),
            },
            Profile {
                name: "decode".into(),
                filters: vec![Box::new(Healthy)],
                scorers: vec![],
                picker: Box::new(RandomUnlessClass(7)),
            },
        ],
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
    let mut pairs = [[0u32; 2]; 2];
    for seed in 0..4_000u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let Some(pick) = decision.pick() else {
            panic!("seed {seed}: no pair in {decision:?}")
        };
        let first = pick.targets.first().expect("a target");
        let decode = first.pair.expect("a pair").decode_position;
        assert!(
            (1..=2).contains(&first.position) && (1..=4).contains(&decode),
            "seed {seed}: {first:?}"
        );
        pairs[(first.position - 1) as usize][((decode - 1) % 2) as usize] += 1;
    }
    assert!(
        pairs.iter().flatten().all(|n| (850..=1150).contains(n)),
        "{pairs:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_pairs_draws_write_their_callers_room_whole_whatever_it_held() {
    let engine = PolicySpec::pair_presets("power_of_two", "power_of_two")
        .expect("the pair spec")
        .validate()
        .expect("the engine");
    let (mut prefills, mut decodes) = (paired(8), paired(8));
    for (at, (prefill, decode)) in prefills.iter_mut().zip(&mut decodes).enumerate() {
        prefill.id = WorkerId(100 + at as u64);
        prefill.has_capacity = true;
        decode.id = WorkerId(200 + at as u64);
        decode.in_flight = at as u32 % 3;
        decode.has_room = true;
    }
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let drawn_into = |facts: &RequestFacts<'_>, room: &mut Decision| {
        let drawn = engine.pair_drawn_for::<false>(facts, &pool, [8, 8], &cx);
        let drawn = drawn.expect("a pair asked by its draws");
        let (mut left, mut right) = ([Candidate::default(); 8], [Candidate::default(); 8]);
        let mut write_left = |fixed: &Candidate, row: &mut Candidate| *row = *fixed;
        let mut write_right = |fixed: &Candidate, row: &mut Candidate| *row = *fixed;
        let mut fallback = Default::default();
        let decided = engine.decide_pair_drawn(
            drawn,
            facts,
            &pool,
            (&prefills, &mut left, &mut write_left),
            (&decodes, &mut right, &mut write_right),
            || (None, None),
            &cx,
            &mut Scratch::new(),
            room,
            &mut fallback,
        );
        assert!(
            !fallback.retried(),
            "an open pair keeps the original tie stream"
        );
        decided
    };
    let mut room = undecided();
    let mut decided = 0u32;
    for seed in 0..64u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let mut alone = undecided();
        let by_draws = drawn_into(&facts, &mut alone);
        assert_eq!(drawn_into(&facts, &mut room), by_draws, "seed {seed}");
        if !by_draws {
            continue;
        }
        decided += 1;
        assert_eq!(
            room, alone,
            "seed {seed}: the room holds a row of another decision"
        );
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let whole = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut Scratch::new());
        assert_eq!(room, whole, "seed {seed}");
    }
    assert!(decided > 0, "no pair was decided by its draws");
}

fn overflow_row(
    position: u32,
    id: u64,
    role: Role,
    in_flight: u32,
    queued: u32,
    kv_permille: Option<u16>,
) -> Candidate {
    let mut row = Candidate::ready(position, WorkerId(id), role);
    row.pair_class = 1;
    row.in_flight = in_flight;
    row.local_overflow = true;
    row.load = kv_permille.map(|kv| view::LoadRow {
        running: in_flight,
        queued,
        kv_usage_permille: kv,
        active_kv_permille: kv,
        ..Default::default()
    });
    row
}

fn overflow_engine(overflow: Option<PdOverflowSpec>) -> Engine {
    let mut engine = Engine::new(
        vec![least_requests_profile(), least_requests_profile()],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    engine.set_pd_overflow(overflow);
    engine
}

fn overflow_constraints() -> Constraints<'static> {
    Constraints {
        allow_local_overflow: true,
        ..Constraints::default()
    }
}

#[test]
fn pd_overflow_omitted_or_unopted_preserves_paired_routing() {
    let prefills = [overflow_row(0, 10, Role::Prefill, 20, 10, Some(200))];
    let decodes = [overflow_row(0, 20, Role::Decode, 0, 0, Some(900))];
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 512,
        ..RequestFacts::default()
    };
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let pool = PoolFacts::default();

    let disabled = overflow_engine(None);
    let opted = overflow_constraints();
    let pick = disabled
        .decide_pair(&facts, &pool, pools, &opted, &opted, &mut Scratch::new())
        .pick()
        .copied()
        .expect("normal paired pick");
    assert_eq!(pick.local_side(), None);
    assert_eq!(pick.targets.first().unwrap().id, WorkerId(10));
    assert_eq!(
        pick.targets.first().unwrap().pair.unwrap().decode_id,
        WorkerId(20)
    );

    let enabled = overflow_engine(Some(PdOverflowSpec::default()));
    let unopted = Constraints::default();
    let pick = enabled
        .decide_pair(
            &facts,
            &pool,
            pools,
            &unopted,
            &unopted,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("unopted caller stays paired");
    assert_eq!(pick.local_side(), None);
    assert_eq!(
        pick.targets.first().unwrap().pair.unwrap().decode_id,
        WorkerId(20)
    );
}

#[test]
fn pd_overflow_prefill_to_decode_triggers_and_enforces_guardrails() {
    let engine = overflow_engine(Some(PdOverflowSpec {
        prefill_load_threshold: 4,
        max_overflow_prompt_tokens: 12_288,
        decode_kv_ceiling_permille: 450,
        decode_surge_kv_threshold_permille: 680,
        prefill_kv_ceiling_permille: 650,
    }));
    let (pool, cx) = (PoolFacts::default(), overflow_constraints());

    let decide = |prefills: &[Candidate],
                  decodes: &[Candidate],
                  prompt_tokens: u32,
                  tried: &[WorkerId],
                  override_tokens: Option<u32>| {
        let facts = RequestFacts {
            model: "m",
            prompt_tokens,
            tried,
            ..RequestFacts::default()
        };
        let overflow = PairOverflow {
            overflow_prompt_tokens: override_tokens,
            ..Default::default()
        };
        let pools = PairPools {
            prefills,
            decodes,
            overflow: override_tokens.map(|_| &overflow),
            ..PairPools::default()
        };
        engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut Scratch::new())
    };

    let unsat_prefills = [
        overflow_row(0, 10, Role::Prefill, 4, 0, Some(200)),
        overflow_row(1, 11, Role::Prefill, 3, 0, Some(200)),
    ];
    let light_decodes = [
        overflow_row(0, 20, Role::Decode, 1, 0, Some(300)),
        overflow_row(1, 21, Role::Decode, 0, 0, Some(150)),
    ];
    let pick = decide(&unsat_prefills, &light_decodes, 2_048, &[], None)
        .pick()
        .copied()
        .expect("paired pick");
    assert_eq!(pick.local_side(), None);

    let sat_prefills = [
        overflow_row(0, 10, Role::Prefill, 4, 0, Some(200)),
        overflow_row(1, 11, Role::Prefill, 2, 2, Some(200)),
    ];
    let pick = decide(&sat_prefills, &light_decodes, 12_288, &[], None)
        .pick()
        .copied()
        .expect("P->D local overflow pick");
    assert_eq!(pick.local_side(), Some(PairSide::Decode));
    assert_eq!(pick.trace.profile, 1);
    let first = pick.targets.first().unwrap();
    assert_eq!(first.id, WorkerId(21));
    assert_eq!(first.position, 1);
    assert!(first.pair.is_none());
    assert_eq!(pick.targets.len(), 2);
    assert_eq!(pick.targets.as_slice()[1].id, WorkerId(20));

    let pick = decide(&sat_prefills, &light_decodes, 12_289, &[], None)
        .pick()
        .copied()
        .expect("long prompt stays paired");
    assert_eq!(pick.local_side(), None);

    let pick = decide(&sat_prefills, &light_decodes, 0, &[], None)
        .pick()
        .copied()
        .expect("unknown prompt size stays paired");
    assert_eq!(pick.local_side(), None);

    let pick = decide(&sat_prefills, &light_decodes, 64, &[], Some(20_000))
        .pick()
        .copied()
        .expect("oversized batch prompt total stays paired");
    assert_eq!(pick.local_side(), None);

    let busy_decodes = [
        overflow_row(0, 20, Role::Decode, 1, 0, Some(451)),
        overflow_row(1, 21, Role::Decode, 1, 0, Some(600)),
    ];
    let pick = decide(&sat_prefills, &busy_decodes, 2_048, &[], None)
        .pick()
        .copied()
        .expect("decode KV above ceiling stays paired");
    assert_eq!(pick.local_side(), None);

    let mut non_local = light_decodes;
    non_local[0].local_overflow = false;
    non_local[1].local_overflow = false;
    let pick = decide(&sat_prefills, &non_local, 2_048, &[], None)
        .pick()
        .copied()
        .expect("disaggregated-only decodes stay paired");
    assert_eq!(pick.local_side(), None);

    // Missing load reads uniformly as 0 KV / 0 running / 0 queued without report-presence gating.
    let unreported_decodes = [overflow_row(0, 20, Role::Decode, 0, 0, None)];
    let pick = decide(&sat_prefills, &unreported_decodes, 2_048, &[], None)
        .pick()
        .copied()
        .expect("unreported capable decode is eligible at 0 KV");
    assert_eq!(pick.local_side(), Some(PairSide::Decode));
    assert_eq!(pick.targets.first().unwrap().id, WorkerId(20));

    let pick = decide(&sat_prefills, &light_decodes, 2_048, &[WorkerId(21)], None)
        .pick()
        .copied()
        .expect("retry overflows onto alternate decode");
    assert_eq!(pick.local_side(), Some(PairSide::Decode));
    assert_eq!(pick.targets.first().unwrap().id, WorkerId(20));
    assert!(pick.targets.first().unwrap().pair.is_none());
}

#[test]
fn pd_overflow_decode_to_prefill_and_hard_filters_and_combined_demands() {
    use crate::engine::demands::{DemandFacts, Demands};

    #[derive(Debug)]
    struct RejectId(WorkerId);
    impl Lifecycle for RejectId {}
    impl Filter for RejectId {
        fn name(&self) -> &'static str {
            "reject-id"
        }
        fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            row.id != self.0
        }
    }

    let mut filtered_prefill = least_requests_profile();
    filtered_prefill
        .filters
        .push(Box::new(RejectId(WorkerId(11))));
    let mut engine = Engine::new(
        vec![filtered_prefill, least_requests_profile()],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    engine.set_pd_overflow(Some(PdOverflowSpec {
        prefill_load_threshold: 4,
        max_overflow_prompt_tokens: 12_288,
        decode_kv_ceiling_permille: 450,
        decode_surge_kv_threshold_permille: 680,
        prefill_kv_ceiling_permille: 650,
    }));

    let (pool, cx) = (PoolFacts::default(), overflow_constraints());
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 32_768,
        ..RequestFacts::default()
    };
    let prefills = [
        overflow_row(0, 10, Role::Prefill, 1, 0, Some(500)),
        overflow_row(1, 11, Role::Prefill, 0, 0, Some(250)),
    ];
    let surging_decodes = [
        overflow_row(0, 20, Role::Decode, 4, 0, Some(680)),
        overflow_row(1, 21, Role::Decode, 6, 0, Some(820)),
    ];

    // Hard filter on prefill profile rejects worker 11 despite lower KV, picking worker 10.
    let pools = PairPools {
        prefills: &prefills,
        decodes: &surging_decodes,
        ..PairPools::default()
    };
    let pick = engine
        .decide_pair(&facts, &pool, pools, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("D->P local overflow respects hard filter");
    assert_eq!(pick.local_side(), Some(PairSide::Prefill));
    assert_eq!(pick.targets.first().unwrap().id, WorkerId(10));

    // D->P combined-phase output_window rejects narrow 4K prefill and falls back to pair.
    let narrow = [
        DemandFacts {
            window: 4_096,
            ..DemandFacts::default()
        },
        DemandFacts {
            window: 4_096,
            ..DemandFacts::default()
        },
    ];
    let local_demands = Demands {
        input_window: 512,
        output_window: 8_192,
        ..Demands::default()
    }
    .held_by_local();
    let narrow_ov = PairOverflow {
        prefill_demands: Some(&narrow),
        local_demands,
        ..Default::default()
    };
    let pools_narrow = PairPools {
        prefills: &prefills,
        decodes: &surging_decodes,
        overflow: Some(&narrow_ov),
        ..PairPools::default()
    };
    let pick = engine
        .decide_pair(&facts, &pool, pools_narrow, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("output_window mismatch falls back to pair");
    assert_eq!(pick.local_side(), None);
    assert!(pick.targets.first().unwrap().pair.is_some());

    // P->D combined-phase prefill_vision rejects language-only decodes and falls back to pair.
    let sat_prefills = [overflow_row(0, 10, Role::Prefill, 5, 0, Some(200))];
    let mut text_only_decode = overflow_row(0, 20, Role::Decode, 0, 0, Some(100));
    text_only_decode.vision = false;
    let decodes = [text_only_decode];
    let short_facts = RequestFacts {
        model: "m",
        prompt_tokens: 512,
        ..RequestFacts::default()
    };
    let vision_demands = Demands {
        prefill_vision: true,
        ..Demands::default()
    }
    .held_by_local();
    let vision_ov = PairOverflow {
        local_demands: vision_demands,
        ..Default::default()
    };
    let pools_vision = PairPools {
        prefills: &sat_prefills,
        decodes: &decodes,
        overflow: Some(&vision_ov),
        ..PairPools::default()
    };
    let pick = engine
        .decide_pair(
            &short_facts,
            &pool,
            pools_vision,
            &cx,
            &cx,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("language-only decode cannot take vision P->D overflow");
    assert_eq!(pick.local_side(), None);

    // Partial decode surge (< 680) or hot prefills (> 650) stay paired.
    let partial_surge = [
        overflow_row(0, 20, Role::Decode, 4, 0, Some(679)),
        overflow_row(1, 21, Role::Decode, 6, 0, Some(820)),
    ];
    let pools_partial = PairPools {
        prefills: &prefills,
        decodes: &partial_surge,
        ..PairPools::default()
    };
    let pick = engine
        .decide_pair(&facts, &pool, pools_partial, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("non-surging decode stays paired");
    assert_eq!(pick.local_side(), None);

    let hot_prefills = [
        overflow_row(0, 10, Role::Prefill, 0, 0, Some(651)),
        overflow_row(1, 11, Role::Prefill, 0, 0, Some(700)),
    ];
    let pools_hot = PairPools {
        prefills: &hot_prefills,
        decodes: &surging_decodes,
        ..PairPools::default()
    };
    let pick = engine
        .decide_pair(&facts, &pool, pools_hot, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("hot prefills stay paired");
    assert_eq!(pick.local_side(), None);
}

#[cfg(feature = "in-process")]
#[test]
fn pd_overflow_sorted_index_matches_fallback_and_marks_uncounted_on_early_stop() {
    use std::{num::NonZeroU32, sync::Arc};

    use rustc_hash::FxHashMap;
    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::{LoadKey, LoadSnapshot},
        model_card::ModelCard,
        runtime::DecodeMembers,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::engine::framework::OverflowLookup;

    let make_worker = |url: &str, kind: WorkerType, local: bool| -> Arc<dyn Worker> {
        let mut builder = <BasicWorkerBuilder>::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"));
        if local {
            builder = builder.label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true");
        }
        Arc::new(builder.build())
    };
    let load_resp = |running: i32, queued: i32, kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: running,
            num_waiting_reqs: queued,
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    let p_workers = vec![
        make_worker("grpc://p0:30000", WorkerType::Prefill, true),
        make_worker("grpc://p1:30001", WorkerType::Prefill, true),
    ];
    let d_workers = vec![
        make_worker("grpc://d-plain:30100", WorkerType::Decode, false),
        make_worker("grpc://d0:30101", WorkerType::Decode, true),
        make_worker("grpc://d1:30102", WorkerType::Decode, true),
        make_worker("grpc://d2:30103", WorkerType::Decode, true),
        make_worker("grpc://d3:30104", WorkerType::Decode, true),
        make_worker("grpc://d4:30105", WorkerType::Decode, true),
    ];
    let all_workers: Vec<Arc<dyn Worker>> =
        p_workers.iter().chain(d_workers.iter()).cloned().collect();
    let loads_vec = vec![
        ("grpc://p0:30000".to_owned(), load_resp(4, 0, 200)),
        ("grpc://p1:30001".to_owned(), load_resp(3, 2, 150)),
        ("grpc://d-plain:30100".to_owned(), load_resp(0, 0, 50)),
        ("grpc://d0:30101".to_owned(), load_resp(0, 0, 100)),
        ("grpc://d1:30102".to_owned(), load_resp(1, 0, 150)),
        ("grpc://d2:30103".to_owned(), load_resp(0, 0, 200)),
        ("grpc://d3:30104".to_owned(), load_resp(0, 0, 250)),
        ("grpc://d4:30105".to_owned(), load_resp(0, 0, 300)),
    ];
    let snap = LoadSnapshot::from_loads_with_sources_for_test(loads_vec, |url| {
        all_workers.iter().find(|w| w.url() == url).cloned()
    });
    let slot_map = |workers: &[Arc<dyn Worker>]| -> FxHashMap<NonZeroU32, u32> {
        workers
            .iter()
            .enumerate()
            .map(|(at, w)| (LoadKey::for_url(w.url()).slot().unwrap(), at as u32))
            .collect()
    };
    let p_slots = slot_map(&p_workers);
    let d_slots = slot_map(&d_workers);
    let p_members = DecodeMembers::from_workers(&p_workers);
    let d_members = DecodeMembers::from_workers(&d_workers);
    let p_index = snap
        .overflow_side_index("m", WorkerType::Prefill, p_members)
        .expect("prefill overflow index matches members");
    let d_index = snap
        .overflow_side_index("m", WorkerType::Decode, d_members)
        .expect("decode overflow index matches members");
    assert!(snap
        .overflow_side_index("m", WorkerType::Decode, DecodeMembers::default())
        .is_none());
    let plain_slot = LoadKey::for_url("grpc://d-plain:30100").slot().unwrap();
    assert!(
        d_index
            .targets_by_kv()
            .all(|(_, _, slot)| slot != plain_slot),
        "unlabelled worker must be excluded from targets_by_kv"
    );

    let prefills = [
        overflow_row(0, 10, Role::Prefill, 4, 0, Some(200)),
        overflow_row(1, 11, Role::Prefill, 3, 2, Some(150)),
    ];
    let mut d_plain = overflow_row(0, 19, Role::Decode, 0, 0, Some(50));
    d_plain.local_overflow = false;
    let decodes = [
        d_plain,
        overflow_row(1, 20, Role::Decode, 0, 0, Some(100)),
        overflow_row(2, 21, Role::Decode, 1, 0, Some(150)),
        overflow_row(3, 22, Role::Decode, 0, 0, Some(200)),
        overflow_row(4, 23, Role::Decode, 0, 0, Some(250)),
        overflow_row(5, 24, Role::Decode, 0, 0, Some(300)),
    ];
    let engine = overflow_engine(Some(PdOverflowSpec {
        prefill_load_threshold: 4,
        max_overflow_prompt_tokens: 12_288,
        decode_kv_ceiling_permille: 450,
        decode_surge_kv_threshold_permille: 680,
        prefill_kv_ceiling_permille: 650,
    }));
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 1_024,
        ..RequestFacts::default()
    };
    let (pool, cx) = (PoolFacts::default(), overflow_constraints());

    let sorted_ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            index: p_index,
            slots: &p_slots,
        }),
        decode_overflow: Some(OverflowLookup {
            index: d_index,
            slots: &d_slots,
        }),
        ..Default::default()
    };
    let sorted_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        overflow: Some(&sorted_ov),
        ..PairPools::default()
    };
    let fallback_pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let sorted_pick = engine
        .decide_pair(&facts, &pool, sorted_pools, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("sorted P->D pick");
    let fallback_pick = engine
        .decide_pair(&facts, &pool, fallback_pools, &cx, &cx, &mut Scratch::new())
        .pick()
        .copied()
        .expect("fallback P->D pick");
    assert_eq!(sorted_pick.local_side(), Some(PairSide::Decode));
    assert_eq!(sorted_pick.targets, fallback_pick.targets);
    assert_eq!(sorted_pick.targets.as_slice()[0].id, WorkerId(20));
    assert_eq!(sorted_pick.targets.as_slice()[3].id, WorkerId(23));
    assert_eq!(sorted_pick.trace.survivors, Survivors::NOT_COUNTED);
    assert_eq!(fallback_pick.trace.survivors, Survivors::counted(5));

    // D->P sorted-vs-fallback parity when all decodes surge.
    let surging_loads = vec![
        ("grpc://p0:30000".to_owned(), load_resp(1, 0, 500)),
        ("grpc://p1:30001".to_owned(), load_resp(0, 0, 200)),
        ("grpc://d-plain:30100".to_owned(), load_resp(2, 0, 700)),
        ("grpc://d0:30101".to_owned(), load_resp(2, 0, 710)),
        ("grpc://d1:30102".to_owned(), load_resp(2, 0, 720)),
        ("grpc://d2:30103".to_owned(), load_resp(2, 0, 730)),
        ("grpc://d3:30104".to_owned(), load_resp(2, 0, 740)),
        ("grpc://d4:30105".to_owned(), load_resp(2, 0, 750)),
    ];
    let surge_snap = LoadSnapshot::from_loads_with_sources_for_test(surging_loads, |url| {
        all_workers.iter().find(|w| w.url() == url).cloned()
    });
    let sp_idx = surge_snap
        .overflow_side_index("m", WorkerType::Prefill, p_members)
        .unwrap();
    let sd_idx = surge_snap
        .overflow_side_index("m", WorkerType::Decode, d_members)
        .unwrap();
    let dp_prefills = [
        overflow_row(0, 10, Role::Prefill, 1, 0, Some(500)),
        overflow_row(1, 11, Role::Prefill, 0, 0, Some(200)),
    ];
    let dp_decodes = [
        overflow_row(0, 19, Role::Decode, 2, 0, Some(700)),
        overflow_row(1, 20, Role::Decode, 2, 0, Some(710)),
        overflow_row(2, 21, Role::Decode, 2, 0, Some(720)),
        overflow_row(3, 22, Role::Decode, 2, 0, Some(730)),
        overflow_row(4, 23, Role::Decode, 2, 0, Some(740)),
        overflow_row(5, 24, Role::Decode, 2, 0, Some(750)),
    ];
    let dp_sorted_ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            index: sp_idx,
            slots: &p_slots,
        }),
        decode_overflow: Some(OverflowLookup {
            index: sd_idx,
            slots: &d_slots,
        }),
        ..Default::default()
    };
    let dp_sorted = engine
        .decide_pair(
            &facts,
            &pool,
            PairPools {
                prefills: &dp_prefills,
                decodes: &dp_decodes,
                overflow: Some(&dp_sorted_ov),
                ..PairPools::default()
            },
            &cx,
            &cx,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("sorted D->P pick");
    let dp_fallback = engine
        .decide_pair(
            &facts,
            &pool,
            PairPools {
                prefills: &dp_prefills,
                decodes: &dp_decodes,
                ..PairPools::default()
            },
            &cx,
            &cx,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("fallback D->P pick");
    assert_eq!(dp_sorted.local_side(), Some(PairSide::Prefill));
    assert_eq!(dp_sorted.targets, dp_fallback.targets);
    assert_eq!(dp_sorted.targets.first().unwrap().id, WorkerId(11));
    assert_eq!(dp_sorted.trace.survivors, Survivors::counted(2));
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_in_process_decode_booking_and_admits_fallback() {
    use std::sync::Arc;

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::PoolRoutingSummary,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, Members, PairAdmission, PairLists,
            PlaceRequest, PublishedList, Unplaced, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
        tracking::lease::{Outcome, ReleaseReason, Side, TransportClass},
    };

    #[derive(Debug)]
    struct Open;
    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }
        fn has_room(&self, _: usize) -> bool {
            true
        }
        fn open_sides(&self) -> (bool, bool) {
            (true, true)
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    let build_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .health_config(no_health_check())
                .build(),
        );
        registry.register(Arc::clone(&worker)).unwrap();
        worker
    };
    let p0 = build_worker("grpc://p0:31000", WorkerType::Prefill);
    let p1 = build_worker("grpc://p1:31001", WorkerType::Prefill);
    let d0 = build_worker("grpc://d0:31100", WorkerType::Decode);
    let d1 = build_worker("grpc://d1:31101", WorkerType::Decode);
    let all = [
        Arc::clone(&p0),
        Arc::clone(&p1),
        Arc::clone(&d0),
        Arc::clone(&d1),
    ];
    let load_resp = |queued: i32, kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_waiting_reqs: queued,
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp(4, 200)),
            (p1.url().to_owned(), load_resp(4, 200)),
            (d0.url().to_owned(), load_resp(0, 350)),
            (d1.url().to_owned(), load_resp(0, 150)),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (_feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 3,
                        "max_overflow_prompt_tokens": 64,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "dcap": {
                    "load_limits": {
                        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 1 },
                        "queues": [{ "priority": 0, "size": 1, "timeout_ms": 200 }]
                    }
                }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" },
                    "admission": "dcap"
                }
            ]
        }"#,
    )
    .expect("valid decode-limit overflow spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated spec");
    let members = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, Some(loads), None));
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    );
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    );
    let every = [0u32, 1];
    let classes = PartnerClasses::number(2, [&every[..], &every[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place_local = |admits: Option<crate::engine::WorkerRule<'_>>| {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        req.admits = admits;
        engine.place(&req).map(|placed| placed.kept())
    };

    // Request 1 reserves d1 against load_limits.decode (pool 1) before dispatch.
    let first = place_local(None).expect("first local decode pick");
    assert!(first.decode.is_none());
    assert_eq!(first.worker.url(), d1.url());

    // Competing request 2 before release must not double-book d1; it must take d0.
    let second = place_local(None).expect("second request avoids booked d1");
    assert!(second.decode.is_none());
    assert_eq!(second.worker.url(), d0.url());

    // With both decodes booked at limit 1, a third request is held rather than double-booking.
    let Err(Unplaced::Held(ticket)) = place_local(None) else {
        panic!("expected third request to be held while both decodes are booked");
    };
    engine.give_up(ticket, ReleaseReason::Abandoned);

    // Cancel request 1 without dispatch: d1's DECODE_POOL booking must be released.
    drop(first);
    let mut third = place_local(None).expect("cancelled d1 booking releases cleanly");
    assert!(third.decode.is_none());
    assert_eq!(third.worker.url(), d1.url());

    // Dispatch request 3: booking converts to an active send and still blocks a competing request.
    third.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) = place_local(None) else {
        panic!("expected competing request to be held while d1 send is in flight");
    };
    engine.give_up(ticket, ReleaseReason::Abandoned);

    // Complete request 3: d1's DECODE_POOL send must release cleanly.
    third.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(third);
    let fourth = place_local(None).expect("completed d1 send releases cleanly");
    assert!(fourth.decode.is_none());
    assert_eq!(fourth.worker.url(), d1.url());
    drop(fourth);
    drop(second);

    // Caller supplying `admits` without `local_admits` must not bypass `admits` via local overflow.
    let block_d1 = |w: &dyn Worker| w.url() != d1.url();
    let guarded = place_local(Some(&block_d1)).expect("stays paired and respects admits");
    assert!(guarded.decode.is_some());
    assert_ne!(guarded.decode.as_ref().unwrap().url(), d1.url());
    bg.abort();
}
