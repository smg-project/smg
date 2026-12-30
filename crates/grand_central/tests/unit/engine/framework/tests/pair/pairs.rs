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
    use std::sync::Arc;

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        overflow::OverflowScope,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::OverflowLookup,
            records::{DecisionClock, Live, PoolRecords},
        },
        stages::StageRegistry,
    };

    let make_worker = |url: &str, kind: WorkerType, local: bool| -> Arc<dyn Worker> {
        let mut builder = <BasicWorkerBuilder>::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check());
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
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let clock = DecisionClock::new();
    let mut p_records = PoolRecords::new(&p_workers, &spec, &clock);
    let mut d_records = PoolRecords::new(&d_workers, &spec, &clock);
    p_records.set_overflow_roster(
        &smg_worker::overflow::PoolOverflowRoster::from_workers(&p_workers)
            .expect("prefill roster"),
    );
    d_records.set_overflow_roster(
        &smg_worker::overflow::PoolOverflowRoster::from_workers(&d_workers).expect("decode roster"),
    );
    let live = Live::of_front(
        spec.engine(),
        &clock,
        std::time::Instant::now(),
        Some(&snap),
        None,
    );
    let mut p_rows = Vec::new();
    let mut d_rows = Vec::new();
    let (prefills, _) = p_records.write(&p_workers, &live, &mut p_rows);
    let (decodes, _) = d_records.write(&d_workers, &live, &mut d_rows);
    for row in prefills.iter_mut().chain(decodes.iter_mut()) {
        row.pair_class = 1;
    }
    let p_snap = p_records
        .overflow_snapshot(&p_workers, Some(&snap))
        .expect("prefill overflow snapshot");
    let d_snap = d_records
        .overflow_snapshot(&d_workers, Some(&snap))
        .expect("decode overflow snapshot");
    assert!(
        d_snap
            .targets_for(OverflowScope::All)
            .0
            .iter()
            .all(|&(_, _, pos)| pos != 0),
        "unlabelled worker must be excluded from targets_for"
    );

    let engine = spec.engine();
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 1_024,
        ..RequestFacts::default()
    };
    let (pool, cx) = (PoolFacts::default(), overflow_constraints());

    let sorted_ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            records: &p_records,
            workers: &p_workers,
            snapshot: Some(&p_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        decode_overflow: Some(OverflowLookup {
            records: &d_records,
            workers: &d_workers,
            snapshot: Some(&d_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        ..Default::default()
    };
    let sorted_pools = PairPools {
        prefills,
        decodes,
        overflow: Some(&sorted_ov),
        ..PairPools::default()
    };
    let fallback_pools = PairPools {
        prefills,
        decodes,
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
    assert_eq!(sorted_pick.targets.as_slice()[0].position, 1);
    assert_eq!(sorted_pick.targets.as_slice()[3].position, 4);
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
    let surge_live = Live::of_front(
        engine,
        &clock,
        std::time::Instant::now(),
        Some(&surge_snap),
        None,
    );
    let (dp_prefills, _) = p_records.write(&p_workers, &surge_live, &mut p_rows);
    let (dp_decodes, _) = d_records.write(&d_workers, &surge_live, &mut d_rows);
    let sp_snap = p_records
        .overflow_snapshot(&p_workers, Some(&surge_snap))
        .expect("surge prefill snapshot");
    let sd_snap = d_records
        .overflow_snapshot(&d_workers, Some(&surge_snap))
        .expect("surge decode snapshot");
    let dp_sorted_ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            records: &p_records,
            workers: &p_workers,
            snapshot: Some(&sp_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        decode_overflow: Some(OverflowLookup {
            records: &d_records,
            workers: &d_workers,
            snapshot: Some(&sd_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        ..Default::default()
    };
    let dp_sorted = engine
        .decide_pair(
            &facts,
            &pool,
            PairPools {
                prefills: dp_prefills,
                decodes: dp_decodes,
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
                prefills: dp_prefills,
                decodes: dp_decodes,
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
    assert_eq!(dp_sorted.targets.first().unwrap().position, 1);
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
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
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

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_in_process_prefix_affinity_preserves_local_side_and_single_lease() {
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
        tracking::lease::{ReleaseReason, Side},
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
    let p0 = build_worker("grpc://pa-p0:31200", WorkerType::Prefill);
    let p1 = build_worker("grpc://pa-p1:31201", WorkerType::Prefill);
    let d0 = build_worker("grpc://pa-d0:31300", WorkerType::Decode);
    let d1 = build_worker("grpc://pa-d1:31301", WorkerType::Decode);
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
    let snap_of = |rows: [(&Arc<dyn Worker>, i32, u16); 4]| {
        LoadSnapshot::from_loads_with_sources_for_test(
            rows.into_iter()
                .map(|(w, q, kv)| (w.url().to_owned(), load_resp(q, kv)))
                .collect(),
            |url| all.iter().find(|w| w.url() == url).cloned(),
        )
    };
    let (feed, loads) = watch::channel(snap_of([
        (&p0, 4, 200),
        (&p1, 4, 200),
        (&d0, 0, 350),
        (&d1, 0, 150),
    ]));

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
            "profiles": {
                "prefill_aff": { "filter": ["healthy"], "score": [{ "prefix-affinity": {} }], "pick": "best" },
                "rr": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "admissions": {
                "both": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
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
                    "profile": { "prefill": "prefill_aff", "decode": "rr" },
                    "admission": "both"
                }
            ]
        }"#,
    )
    .expect("valid prefix-affinity overflow spec");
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
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every = [0u32, 1];
    let classes = PartnerClasses::number(2, [&every[..], &every[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = || {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        engine.place(&req)
    };

    // P->D under prefix-affinity: local_side(Decode) survives overlap::state, places Single, and books DECODE_POOL.
    let first = place().expect("P->D local pick placed under prefix-affinity");
    assert!(first.decode.is_none());
    assert_eq!(first.worker.url(), d1.url());
    assert_eq!(first.lease_side(), Some(Side::Single));
    let second = place().expect("second P->D pick avoids booked d1");
    assert!(second.decode.is_none());
    assert_eq!(second.worker.url(), d0.url());
    assert_eq!(second.lease_side(), Some(Side::Single));
    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("expected third P->D request held when both decodes are booked");
    };
    engine.give_up(ticket, ReleaseReason::Abandoned);
    drop(first);
    drop(second);

    // D->P under prefix-affinity: local_side(Prefill) survives overlap::state, places Single, and books FIRST_POOL.
    feed.send(snap_of([
        (&p0, 0, 500),
        (&p1, 0, 200),
        (&d0, 2, 720),
        (&d1, 2, 850),
    ]))
    .unwrap();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let dp1 = place().expect("D->P local pick placed under prefix-affinity");
    assert!(dp1.decode.is_none());
    assert_eq!(dp1.worker.url(), p1.url());
    assert_eq!(dp1.lease_side(), Some(Side::Single));
    let dp2 = place().expect("second D->P pick avoids booked p1");
    assert!(dp2.decode.is_none());
    assert_eq!(dp2.worker.url(), p0.url());
    assert_eq!(dp2.lease_side(), Some(Side::Single));
    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("expected third D->P request held when both prefills are booked");
    };
    engine.give_up(ticket, ReleaseReason::Abandoned);
    drop(dp1);
    drop(dp2);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_disabled_for_named_prefill_decode_and_both_targets() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    let p0 = build_worker("grpc://named-p0:31400", WorkerType::Prefill);
    let p1 = build_worker("grpc://named-p1:31401", WorkerType::Prefill);
    let d0 = build_worker("grpc://named-d0:31500", WorkerType::Decode);
    let d1 = build_worker("grpc://named-d1:31501", WorkerType::Decode);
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
    let snap_of = |rows: [(&Arc<dyn Worker>, i32, u16); 4]| {
        LoadSnapshot::from_loads_with_sources_for_test(
            rows.into_iter()
                .map(|(w, q, kv)| (w.url().to_owned(), load_resp(q, kv)))
                .collect(),
            |url| all.iter().find(|w| w.url() == url).cloned(),
        )
    };
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every = [0u32, 1];
    let classes = PartnerClasses::number(2, [&every[..], &every[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    let run_case = |prefill_profile: &'static str,
                    decode_profile: &'static str,
                    snap: Arc<LoadSnapshot>| {
        let registry = Arc::clone(&registry);
        let p_list = &p_list;
        let d_list = &d_list;
        let classes = &classes;
        async move {
            let text = format!(
                r#"{{
                    "apiVersion": "smg.policy/v1",
                    "generation": 1,
                    "view": {{
                        "routing_key": {{
                            "sources": [
                                {{ "header": "x-session-id" }},
                                {{ "header": "x-smg-target-worker", "target": true }}
                            ]
                        }}
                    }},
                    "plans": {{
                        "pd-pair": {{
                            "overflow": {{
                                "prefill_load_threshold": 3,
                                "max_overflow_prompt_tokens": 64,
                                "decode_kv_ceiling_permille": 450,
                                "decode_surge_kv_threshold_permille": 680,
                                "prefill_kv_ceiling_permille": 650
                            }}
                        }}
                    }},
                    "profiles": {{
                        "rr": {{ "filter": ["healthy"], "pick": "round-robin" }},
                        "ring": {{ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }}
                    }},
                    "bindings": [
                        {{
                            "match": {{ "model": "*" }},
                            "plan": "pd-pair",
                            "profile": {{ "prefill": "{prefill_profile}", "decode": "{decode_profile}" }}
                        }}
                    ]
                }}"#
            );
            let doc: PolicySpec = serde_json::from_str(&text).expect("valid target policy");
            let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[])
                .expect("validated target spec");
            let (_feed, loads) = watch::channel(snap);
            let members = registry as Arc<dyn Members>;
            let (engine, task) = InProcess::start(spec, WorkerData::of(members, Some(loads), None));
            #[expect(
                clippy::disallowed_methods,
                reason = "drives InProcess background task for the duration of this test"
            )]
            let bg = tokio::spawn(task);
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let place = |target: Option<&str>| {
                let lists = PairLists::of(p_list.lent(), d_list.lent(), classes, &Open);
                let headers_named = [("x-smg-target-worker", target.unwrap_or("0"))];
                let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
                req.prompt.tokens = Some(&prompt);
                req.local_overflow = Some(&local_overflow);
                if target.is_some() {
                    req.headers = &headers_named;
                }
                let placed = engine.place(&req).expect("placed");
                (
                    placed.worker.url().to_owned(),
                    placed.decode.as_ref().map(|w| w.url().to_owned()),
                )
            };
            let unnamed = place(None);
            let named = place(Some("1"));
            bg.abort();
            (unnamed, named)
        }
    };

    let pd_saturated = snap_of([(&p0, 4, 200), (&p1, 4, 200), (&d0, 0, 350), (&d1, 0, 150)]);
    let dp_surging = snap_of([(&p0, 0, 500), (&p1, 0, 200), (&d0, 2, 720), (&d1, 2, 850)]);

    // Named::Prefill: x-smg-target-worker names prefill 1; must stay paired on p1 despite P->D saturation.
    let (unnamed, named) = run_case("ring", "rr", Arc::clone(&pd_saturated)).await;
    assert!(unnamed.1.is_none(), "unnamed request overflows locally");
    assert_eq!(named.0, p1.url());
    assert!(
        named.1.is_some(),
        "Named::Prefill must not bypass named prefill via overflow"
    );

    // Named::Decode: x-smg-target-worker names decode 1; must stay paired on d1 despite D->P surge.
    let (unnamed, named) = run_case("rr", "ring", Arc::clone(&dp_surging)).await;
    assert!(unnamed.1.is_none(), "unnamed request overflows locally");
    assert_eq!(named.1.as_deref(), Some(d1.url()));

    // Named::Both: x-smg-target-worker names (p1, d1); must stay paired under both P->D and D->P pressure.
    let (unnamed, named) = run_case("ring", "ring", pd_saturated).await;
    assert!(unnamed.1.is_none(), "unnamed request overflows locally");
    assert_eq!(
        (named.0.as_str(), named.1.as_deref()),
        (p1.url(), Some(d1.url()))
    );

    let (unnamed, named) = run_case("ring", "ring", dp_surging).await;
    assert!(unnamed.1.is_none(), "unnamed request overflows locally");
    assert_eq!(
        (named.0.as_str(), named.1.as_deref()),
        (p1.url(), Some(d1.url()))
    );
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_retains_fallback_load_keys_for_custom_workers() {
    use std::sync::Arc;

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::{LoadKey, LoadSnapshot},
        model_card::ModelCard,
        registry::{RoutingSnapshot, WorkerRegistry},
        test_support::{no_health_check, without_runtime_state},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, Members, PairAdmission, PairLists,
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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

    let make_custom = |url: &str, kind: WorkerType| {
        without_runtime_state(Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .health_config(no_health_check())
                .build(),
        ))
    };
    let p0 = make_custom("grpc://custom-slot-p0:32000", WorkerType::Prefill);
    let d0 = make_custom("grpc://custom-slot-d0:32100", WorkerType::Decode);
    let d1 = make_custom("grpc://custom-slot-d1:32101", WorkerType::Decode);
    let all = [Arc::clone(&p0), Arc::clone(&d0), Arc::clone(&d1)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }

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
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (feed, loads) = watch::channel(Arc::new(LoadSnapshot::default()));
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

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
    let p_list = PublishedList::new(Arc::clone(&prefills));
    let d_list = PublishedList::new(Arc::clone(&decodes));
    let p_classes = [0u32];
    let d_classes = [0u32, 1];
    let classes = PartnerClasses::number(2, [&p_classes[..], &d_classes[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // Unrelated URLs allocated before any load report must not interfere with custom worker pools.
    let interloper0 = LoadKey::for_url("grpc://custom-slot-interloper-0:32998");
    let interloper1 = LoadKey::for_url("grpc://custom-slot-interloper-1:32999");

    // First placement builds PoolRecords before any load report exists for the custom workers.
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    let mut init_req = PlaceRequest::of("m", WorkerLists::Pair(lists));
    init_req.prompt.tokens = Some(&prompt);
    init_req.local_overflow = Some(&local_overflow);
    let initial = engine.place(&init_req).expect("initial pair placement");
    assert!(initial.decode.is_some());
    drop(initial);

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
            (p0.url().to_owned(), load_resp(5, 200)),
            (d0.url().to_owned(), load_resp(0, 350)),
            (d1.url().to_owned(), load_resp(0, 120)),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    feed.send(snap).unwrap();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
    req.prompt.tokens = Some(&prompt);
    req.local_overflow = Some(&local_overflow);
    let placed = engine.place(&req).expect("overflow pick on custom worker");
    assert!(placed.decode.is_none());
    assert_eq!(placed.worker.url(), d1.url());
    drop(interloper0);
    drop(interloper1);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[test]
fn pd_overflow_bounded_probes_on_large_pool() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::{LocalAdmits, OverflowLookup},
            records::{DecisionClock, Live, PoolRecords},
        },
        stages::StageRegistry,
    };

    const LARGE: usize = 128;
    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let load_resp = |running: i32, kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: running,
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    let p_workers = vec![make_worker("grpc://big-p0:33000", WorkerType::Prefill)];
    let d_workers: Vec<Arc<dyn Worker>> = (0..LARGE)
        .map(|i| {
            make_worker(
                &format!("grpc://big-d{i}:{}", 33100 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all_workers: Vec<Arc<dyn Worker>> =
        p_workers.iter().chain(d_workers.iter()).cloned().collect();
    let mut loads_vec = vec![(p_workers[0].url().to_owned(), load_resp(5, 200))];
    for w in &d_workers {
        loads_vec.push((w.url().to_owned(), load_resp(0, 0)));
    }
    let snap = LoadSnapshot::from_loads_with_sources_for_test(loads_vec, |url| {
        all_workers.iter().find(|w| w.url() == url).cloned()
    });

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let clock = DecisionClock::new();
    let mut p_records = PoolRecords::new(&p_workers, &spec, &clock);
    let mut d_records = PoolRecords::new(&d_workers, &spec, &clock);
    p_records.set_overflow_roster(
        &smg_worker::overflow::PoolOverflowRoster::from_workers(&p_workers)
            .expect("prefill roster"),
    );
    d_records.set_overflow_roster(
        &smg_worker::overflow::PoolOverflowRoster::from_workers(&d_workers).expect("decode roster"),
    );
    let live = Live::of_front(
        spec.engine(),
        &clock,
        std::time::Instant::now(),
        Some(&snap),
        None,
    );
    let mut p_rows = Vec::new();
    let mut d_rows = Vec::new();
    let (prefills, _) = p_records.write(&p_workers, &live, &mut p_rows);
    let (decodes, _) = d_records.write(&d_workers, &live, &mut d_rows);
    for row in prefills.iter_mut().chain(decodes.iter_mut()) {
        row.pair_class = 1;
    }
    let p_snap = p_records
        .overflow_snapshot(&p_workers, Some(&snap))
        .expect("prefill snapshot");
    let d_snap = d_records
        .overflow_snapshot(&d_workers, Some(&snap))
        .expect("decode snapshot");
    let engine = spec.engine();
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 128,
        ..RequestFacts::default()
    };
    let (pool, cx) = (PoolFacts::default(), overflow_constraints());

    // 1. 128 tied kv=0 decodes: stops immediately once MAX_TARGETS (4) tied optimal targets are filled.
    let checks = AtomicUsize::new(0);
    let accept_all = |_: &dyn Worker| {
        checks.fetch_add(1, Ordering::Relaxed);
        true
    };
    let ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            records: &p_records,
            workers: &p_workers,
            snapshot: Some(&p_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        decode_overflow: Some(OverflowLookup {
            records: &d_records,
            workers: &d_workers,
            snapshot: Some(&d_snap),
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        local_admits: Some(LocalAdmits {
            prefills: &p_workers,
            decodes: &d_workers,
            rule: &accept_all,
        }),
        ..Default::default()
    };
    let pick = engine
        .decide_pair(
            &facts,
            &pool,
            PairPools {
                prefills,
                decodes,
                overflow: Some(&ov),
                ..PairPools::default()
            },
            &cx,
            &cx,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("tied P->D pick");
    assert_eq!(pick.local_side(), Some(PairSide::Decode));
    assert_eq!(pick.targets.len(), 4);
    assert_eq!(pick.trace.survivors, Survivors::NOT_COUNTED);
    assert_eq!(
        checks.load(Ordering::Relaxed),
        4,
        "tied kv=0 pool must stop after collecting MAX_TARGETS without scanning all {LARGE} workers"
    );

    // 2. Worst-case all-rejected indexed pool: capped at 32 ranked + 8 rotating tail probes (40).
    let reject_checks = AtomicUsize::new(0);
    let reject_all = |_: &dyn Worker| {
        reject_checks.fetch_add(1, Ordering::Relaxed);
        false
    };
    let ov_reject = PairOverflow {
        local_admits: Some(LocalAdmits {
            prefills: &p_workers,
            decodes: &d_workers,
            rule: &reject_all,
        }),
        ..ov
    };
    let fallback_pair = engine
        .decide_pair(
            &facts,
            &pool,
            PairPools {
                prefills,
                decodes,
                overflow: Some(&ov_reject),
                ..PairPools::default()
            },
            &cx,
            &cx,
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("falls back to normal pair");
    assert_eq!(fallback_pair.local_side(), None);
    assert_eq!(reject_checks.load(Ordering::Relaxed), 40);
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_saturation_aggregate_across_32_worker_boundary() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    const COUNT: usize = 33;
    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let prefills_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://sat33-p{i}:{}", 34000 + i),
                WorkerType::Prefill,
            )
        })
        .collect();
    let decodes_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://sat33-d{i}:{}", 34100 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all: Vec<Arc<dyn Worker>> = prefills_vec
        .iter()
        .chain(decodes_vec.iter())
        .cloned()
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }

    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap_all = |p_kv: u16, d_kv: u16, skip_last_p: bool, skip_last_d: bool| {
        let mut entries = Vec::new();
        for (i, w) in prefills_vec.iter().enumerate() {
            if !(skip_last_p && i + 1 == COUNT) {
                entries.push((w.url().to_owned(), load_resp(p_kv)));
            }
        }
        for (i, w) in decodes_vec.iter().enumerate() {
            if !(skip_last_d && i + 1 == COUNT) {
                entries.push((w.url().to_owned(), load_resp(d_kv)));
            }
        }
        LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
            all.iter().find(|w| w.url() == url).cloned()
        })
    };

    let (feed, loads) = watch::channel(snap_all(100, 100, false, false));
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from(prefills_vec.clone());
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_vec.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every: Vec<u32> = (0..COUNT as u32).collect();
    let classes = PartnerClasses::number(COUNT, [&every[..], &every[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = || {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        engine.place(&req).expect("placed")
    };

    // 32 prefills at in_flight=4 + 33rd at in_flight=3 (reported running=0, queued=0): unsaturated.
    for w in &prefills_vec[..COUNT - 1] {
        for _ in 0..4 {
            w.increment_load();
        }
    }
    for _ in 0..3 {
        prefills_vec[COUNT - 1].increment_load();
    }
    assert!(
        place().decode.is_some(),
        "33rd prefill below threshold keeps paired"
    );

    // Bump 33rd prefill to in_flight=4: all 33 meet threshold -> saturates and overflows P->D.
    prefills_vec[COUNT - 1].increment_load();
    let p2d = place();
    assert!(
        p2d.decode.is_none(),
        "33 prefills at in_flight=4 must saturate"
    );
    assert!(decodes_vec.iter().any(|d| d.url() == p2d.worker.url()));
    drop(p2d);

    // Partial load report (33rd prefill unreported): still saturated at 4, unsaturated at 3.
    feed.send(snap_all(100, 100, true, false)).unwrap();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert!(
        place().decode.is_none(),
        "partial report with all 33 at in_flight=4 still saturates"
    );
    prefills_vec[COUNT - 1].decrement_load();
    assert!(
        place().decode.is_some(),
        "partial report with 33rd at in_flight=3 stays paired"
    );

    // Marking the lone unsaturated 33rd prefill overloaded saturates the pool; clearing restores paired.
    prefills_vec[COUNT - 1].set_overloaded(true);
    assert!(
        place().decode.is_none(),
        "overloaded 33rd prefill completes saturation"
    );
    prefills_vec[COUNT - 1].set_overloaded(false);
    assert!(
        place().decode.is_some(),
        "clearing overload restores paired"
    );

    // Reset prefill in-flight load and test 33-decode surge boundary (full vs partial report).
    for w in &prefills_vec[..COUNT - 1] {
        for _ in 0..4 {
            w.decrement_load();
        }
    }
    for _ in 0..3 {
        prefills_vec[COUNT - 1].decrement_load();
    }
    feed.send(snap_all(100, 750, false, true)).unwrap();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert!(
        place().decode.is_some(),
        "33rd decode unreported (kv=0) prevents surge"
    );
    feed.send(snap_all(100, 750, false, false)).unwrap();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let d2p = place();
    assert!(
        d2p.decode.is_none(),
        "all 33 decodes at kv=750 must trigger D->P"
    );
    assert!(prefills_vec.iter().any(|p| p.url() == d2p.worker.url()));
    drop(d2p);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_mixed_binding_and_custom_places_do_not_exhaust_probes() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    const OUTSIDE: usize = 32;
    const INSIDE: usize = 33;
    const TOTAL: usize = OUTSIDE + INSIDE;
    let make = |url: &str, kind: WorkerType, tier: &str| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .label("tier", tier)
                .build(),
        )
    };
    let prefills_vec: Vec<Arc<dyn Worker>> = (0..TOTAL)
        .map(|i| {
            let tier = if i < OUTSIDE { "other" } else { "target" };
            make(
                &format!("grpc://mix-p{i}:{}", 35000 + i),
                WorkerType::Prefill,
                tier,
            )
        })
        .collect();
    let decodes_vec: Vec<Arc<dyn Worker>> = (0..TOTAL)
        .map(|i| {
            let tier = if i < OUTSIDE { "other" } else { "target" };
            make(
                &format!("grpc://mix-d{i}:{}", 35100 + i),
                WorkerType::Decode,
                tier,
            )
        })
        .collect();
    let all: Vec<Arc<dyn Worker>> = prefills_vec
        .iter()
        .chain(decodes_vec.iter())
        .cloned()
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }

    // Outside prefills stay idle (in_flight=0); inside prefills are saturated (in_flight=4).
    for w in &prefills_vec[OUTSIDE..] {
        for _ in 0..4 {
            w.increment_load();
        }
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut entries = Vec::new();
    for w in &prefills_vec {
        entries.push((w.url().to_owned(), load_resp(100)));
    }
    // 32 outside decodes have lower KV (50) than all 33 inside decodes (200..232).
    for (i, w) in decodes_vec.iter().enumerate() {
        let kv = if i < OUTSIDE {
            50
        } else {
            200 + (i - OUTSIDE) as u16
        };
        entries.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);

    // 1. Binding label-scoped pool: 32 lower-KV outside decodes + 32 idle outside prefills
    // must neither prevent saturation nor exhaust target probes for the 33 in-binding workers.
    let label_doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "labels": ["tier=target"] },
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "labels": ["tier=target"],
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid label policy");
    let label_spec =
        AppliedSpec::validate_in(&label_doc, &StageRegistry::builtin().holding_labels(), &[])
            .expect("validated");
    let (label_engine, label_task) = InProcess::start(
        label_spec,
        WorkerData::of(
            Arc::clone(&registry) as Arc<dyn Members>,
            Some(loads.clone()),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_label = tokio::spawn(label_task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from(prefills_vec.clone());
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_vec.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every: Vec<u32> = (0..TOTAL as u32).collect();
    let classes = PartnerClasses::number(TOTAL, vec![&every[..]; TOTAL]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
    req.prompt.tokens = Some(&prompt);
    req.local_overflow = Some(&local_overflow);
    let picked = label_engine
        .place(&req)
        .expect("in-binding P->D overflow succeeds");
    assert!(picked.decode.is_none());
    assert_eq!(picked.worker.url(), decodes_vec[OUTSIDE].url());
    drop(picked);
    bg_label.abort();

    // 2. Caller-supplied `prefill_places` / `decode_places` (33 allowed, 32 lower-KV outside):
    // out-of-places workers must not exhaust the 32-probe target budget.
    let plain_doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid plain policy");
    let plain_spec =
        AppliedSpec::validate_in(&plain_doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (plain_engine, plain_task) = InProcess::start(
        plain_spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_plain = tokio::spawn(plain_task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    // 2. Caller-supplied custom `prefill_places` / `decode_places`:
    // (a) 32 allowed inside + 32 lower-KV outside must succeed without outside workers consuming probes.
    let allowed_32: Vec<u32> = (OUTSIDE as u32..(OUTSIDE + 32) as u32).collect();
    let mut custom_lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    custom_lists.prefill_places = Some(&allowed_32);
    custom_lists.decode_places = Some(&allowed_32);
    let mut custom_req = PlaceRequest::of("m", WorkerLists::Pair(custom_lists));
    custom_req.prompt.tokens = Some(&prompt);
    custom_req.local_overflow = Some(&local_overflow);
    let custom_picked = plain_engine
        .place(&custom_req)
        .expect("custom places (<= 32) P->D overflow succeeds");
    assert!(custom_picked.decode.is_none());
    assert_eq!(custom_picked.worker.url(), decodes_vec[OUTSIDE].url());
    drop(custom_picked);

    // (b) 33 allowed inside on an unindexed custom scope hits MAX_OVERFLOW_PROBES (32) and stays paired.
    let allowed_33: Vec<u32> = (OUTSIDE as u32..TOTAL as u32).collect();
    let mut capped_lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    capped_lists.prefill_places = Some(&allowed_33);
    capped_lists.decode_places = Some(&allowed_33);
    let mut capped_req = PlaceRequest::of("m", WorkerLists::Pair(capped_lists));
    capped_req.prompt.tokens = Some(&prompt);
    capped_req.local_overflow = Some(&local_overflow);
    let capped_picked = plain_engine
        .place(&capped_req)
        .expect("custom places (> 32) stays paired under fallback probe cap");
    assert!(capped_picked.decode.is_some());
    drop(capped_picked);
    drop(feed);
    bg_plain.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_local_prefill_retains_cached_token_credit_through_dispatch() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
        tracking::lease::Side,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://credit-p0:36000", WorkerType::Prefill);
    let d0 = make("grpc://credit-d0:36100", WorkerType::Decode);
    let all = [Arc::clone(&p0), Arc::clone(&d0)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp(150)),
            (d0.url().to_owned(), load_resp(800)),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "block_size": 64 },
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": {
                "prefill_aff": {
                    "filter": ["healthy"],
                    "score": [{ "prefix-affinity": {} }],
                    "pick": "best"
                },
                "rr": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "admissions": {
                "uncached_cap": {
                    "load_limits": {
                        "prefill": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }],
                        "decode": [{ "limit": 100000, "metrics": [{ "name": "sent.uncached_tokens" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 1 },
                        "queues": [{ "priority": 0, "size": 4, "timeout_ms": 200 }]
                    }
                }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "prefill_aff", "decode": "rr" },
                    "admission": "uncached_cap"
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every = [0u32];
    let classes = PartnerClasses::number(1, [&every[..], &every[..]]);
    let local_overflow = crate::engine::LocalOverflow::default();
    let cached_prompt: Vec<u32> = (0..4096u32).collect();
    let fresh_prompt: Vec<u32> = (100_000..102_048u32).collect();

    let place = |use_cached: bool| {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(if use_cached {
            &cached_prompt
        } else {
            &fresh_prompt
        });
        req.local_overflow = Some(&local_overflow);
        engine.place(&req)
    };

    // Warm p0's predictor with the 4096-token prompt via D->P local overflow.
    let mut warm = place(true).expect("initial D->P miss fits 4096 limit");
    assert!(warm.decode.is_none());
    assert_eq!(warm.worker.url(), p0.url());
    warm.sent(Side::Single);
    drop(warm);

    // Repeat the fully cached 4096-token prompt via D->P local overflow:
    // overlap must be preserved and dispatch must credit the cached tokens under sent.uncached_tokens.
    let mut cached_pick = place(true).expect("cached D->P pick");
    assert!(cached_pick.decode.is_none());
    assert_eq!(cached_pick.worker.url(), p0.url());
    assert!(
        cached_pick.overlap.of > 0 && cached_pick.overlap.blocks == cached_pick.overlap.of,
        "D->P local pick must retain selected prefill's overlap, got {:?}",
        cached_pick.overlap
    );
    cached_pick.sent(Side::Single);

    // With cached_pick dispatched and in flight, a 2048-token uncached prompt must still fit under
    // the 4096 sent.uncached_tokens limit (would be held if cached_pick had been charged all 4096).
    let fresh =
        place(false).expect("cached D->P dispatch must not overcharge sent.uncached_tokens");
    assert!(fresh.decode.is_none());
    drop(fresh);
    drop(cached_pick);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_preserves_row_reuse_at_rest() {
    use std::{cell::Cell, sync::Arc};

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
            framework::pair_classes::PartnerClasses, records::RECORDS_WRITTEN, InProcess, Members,
            PairAdmission, PairLists, PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    const COUNT: usize = 64;
    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let prefills_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://rest64-p{i}:{}", 37000 + i),
                WorkerType::Prefill,
            )
        })
        .collect();
    let decodes_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://rest64-d{i}:{}", 37100 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all: Vec<Arc<dyn Worker>> = prefills_vec
        .iter()
        .chain(decodes_vec.iter())
        .cloned()
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut entries = Vec::new();
    for w in &prefills_vec {
        entries.push((w.url().to_owned(), load_resp(100)));
    }
    for (i, w) in decodes_vec.iter().enumerate() {
        entries.push((w.url().to_owned(), load_resp(100 + (i as u16) * 2)));
    }
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    assert!(spec.engine().pair_rows_stand(&RequestFacts {
        model: "m",
        ..RequestFacts::default()
    }));
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from(prefills_vec.clone());
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_vec.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let every: Vec<u32> = (0..COUNT as u32).collect();
    let classes = PartnerClasses::number(COUNT, [&every[..], &every[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = || {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        engine.place(&req).expect("placed")
    };

    // Warm thread-local buffers once.
    let warm = place();
    assert!(warm.decode.is_some());
    drop(warm);

    // Repeated at-rest paired decision reuses cached rows without refreshing all 64 workers.
    RECORDS_WRITTEN.with(|w| w.set(0));
    let steady = place();
    assert!(steady.decode.is_some());
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 0);
    drop(steady);

    // Saturate all 64 prefills via live in_flight: overflow fires with ZERO row refreshes.
    for w in &prefills_vec {
        for _ in 0..4 {
            w.increment_load();
        }
    }
    RECORDS_WRITTEN.with(|w| w.set(0));
    let overflowed = place();
    assert!(overflowed.decode.is_none());
    assert_eq!(overflowed.worker.url(), decodes_vec[0].url());
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 0);
    drop(overflowed);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_circuit_open_and_stalled_overloaded_decode_trigger_surge_in_o1() {
    use std::{sync::Arc, time::Duration};

    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::{PoolRoutingSummary, StallReason},
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, Members, PairAdmission, PairLists,
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    const COUNT: usize = 64;
    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    window_duration: Duration::from_secs(60),
                })
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let prefills_vec: Vec<Arc<dyn Worker>> = (0..4)
        .map(|i| {
            make(
                &format!("grpc://unr64-p{i}:{}", 37200 + i),
                WorkerType::Prefill,
            )
        })
        .collect();
    let decodes_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://unr64-d{i}:{}", 37300 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all: Vec<Arc<dyn Worker>> = prefills_vec
        .iter()
        .chain(decodes_vec.iter())
        .cloned()
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut entries = Vec::new();
    for w in &prefills_vec {
        entries.push((w.url().to_owned(), load_resp(100)));
    }
    for (i, w) in decodes_vec.iter().enumerate() {
        let kv = if i < 4 { 100 } else { 800 };
        entries.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from(prefills_vec.clone());
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_vec.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let all_decodes: Vec<u32> = (0..COUNT as u32).collect();
    let classes = PartnerClasses::number(COUNT, vec![&all_decodes[..]; prefills.len()]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = || {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        engine.place(&req).expect("placed")
    };

    // d0..d3 are low-KV: trip d0's circuit breaker, stall d1 (unreachable), stall d2 (wedged),
    // and mark d3 BOTH overloaded AND stalled. All 60 remaining decodes surge -> O(1) D->P overflow.
    decodes_vec[0].record_outcome(500);
    assert!(decodes_vec[1].set_stall(Some(StallReason::Unreachable)));
    assert!(decodes_vec[2].set_stall(Some(StallReason::Wedged)));
    assert!(decodes_vec[3].set_overloaded(true));
    assert!(decodes_vec[3].set_stall(Some(StallReason::Unreachable)));

    let picked = place();
    assert!(
        picked.decode.is_none(),
        "64-decode pool with circuit-open/stalled/stalled+overloaded low-KV decodes must overflow in O(1)"
    );
    assert_eq!(picked.worker.url(), prefills_vec[0].url());
    drop(picked);

    // Clearing stall on overloaded d3 makes d3 alive again -> surge clears -> paired placement.
    assert!(decodes_vec[3].set_stall(None));
    let paired = place();
    assert!(paired.decode.is_some());
    drop(paired);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_asks_local_caches_answer_between_overlap_and_placement() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://cache-local-p0:37400", WorkerType::Prefill);
    let p1 = make("grpc://cache-local-p1:37401", WorkerType::Prefill);
    let d0 = make("grpc://cache-local-d0:37410", WorkerType::Decode);
    let all = [Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&d0)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp(100)),
            (p1.url().to_owned(), load_resp(200)),
            (d0.url().to_owned(), load_resp(800)),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "block_size": 64 },
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": {
                "prefill_aff": {
                    "filter": ["healthy"],
                    "score": [{ "prefix-affinity": {} }],
                    "pick": "best"
                },
                "rr": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "prefill_aff", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let classes = PartnerClasses::number(1, [&[0u32][..], &[0u32][..]]);
    let prompt: Vec<u32> = (0..128u32).collect();

    // Case 1: admits(p0) returns true in select_overflow_targets (call 1) and overlap::sent_to
    // (call 2), and would flip to false on call 3. Placement must reuse the cached true answer.
    let p0_calls = AtomicUsize::new(0);
    let p0_url = p0.url();
    let admits_true_then_false = |w: &dyn Worker| {
        if w.url() == p0_url {
            p0_calls.fetch_add(1, Ordering::Relaxed) < 2
        } else {
            true
        }
    };
    let local_overflow = crate::engine::LocalOverflow {
        admits: Some(&admits_true_then_false),
        ..Default::default()
    };
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
    req.prompt.tokens = Some(&prompt);
    req.local_overflow = Some(&local_overflow);
    let picked = engine.place(&req).expect("placed");
    assert!(picked.decode.is_none());
    assert_eq!(picked.worker.url(), p0_url);
    assert_eq!(
        p0_calls.load(Ordering::Relaxed),
        2,
        "local_side_worker must reuse asks_local's cached answer without calling admits a 3rd time"
    );
    drop(picked);

    // Case 2: admits(p0) returns true in select_overflow_targets (call 1), false in overlap::sent_to
    // (call 2 -> overlap records p1), and would flip back to true on call 3. Placement must pick p1.
    let p0_calls_2 = AtomicUsize::new(0);
    let admits_reject_in_overlap = |w: &dyn Worker| {
        if w.url() == p0_url {
            p0_calls_2.fetch_add(1, Ordering::Relaxed) != 1
        } else {
            true
        }
    };
    let local_overflow_2 = crate::engine::LocalOverflow {
        admits: Some(&admits_reject_in_overlap),
        ..Default::default()
    };
    let mut req2 = PlaceRequest::of("m", WorkerLists::Pair(lists));
    req2.prompt.tokens = Some(&prompt);
    req2.local_overflow = Some(&local_overflow_2);
    let picked2 = engine.place(&req2).expect("placed");
    assert!(picked2.decode.is_none());
    assert_eq!(picked2.worker.url(), p1.url());
    assert_eq!(p0_calls_2.load(Ordering::Relaxed), 2);
    drop(picked2);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_scoped_profile_preserves_request_vetoes_after_written() {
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
            framework::{pair_classes::PartnerClasses, DecisionScope, Filter},
            view::{Candidate, Constraints, PoolFacts, RequestFacts},
            InProcess, Members, PairAdmission, PairLists, PlaceRequest, PublishedList, WorkerData,
            WorkerLists,
        },
        stages::{Lifecycle, StageRegistry},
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
    }

    #[derive(Debug)]
    struct ShownFilter;
    impl Lifecycle for ShownFilter {}
    impl DecisionScope for ShownFilter {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }
    impl Filter for ShownFilter {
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

    const COUNT: usize = 40;
    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://veto-scoped-p0:37500", WorkerType::Prefill);
    let decodes_vec: Vec<Arc<dyn Worker>> = (0..COUNT)
        .map(|i| {
            make(
                &format!("grpc://veto-scoped-d{i}:{}", 37510 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let mut all = vec![Arc::clone(&p0)];
    all.extend(decodes_vec.iter().cloned());
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut entries = vec![(p0.url().to_owned(), load_resp(100))];
    for (i, w) in decodes_vec.iter().enumerate() {
        let kv = if i == 0 { 100 } else { 800 };
        entries.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": {
                "scoped": { "filter": ["healthy", "shown"], "pick": "round-robin" },
                "rr": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "scoped" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let mut catalog = StageRegistry::builtin();
    catalog.filter("shown", || Box::new(ShownFilter)).unwrap();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_vec.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let all_decodes: Vec<u32> = (0..COUNT as u32).collect();
    let classes = PartnerClasses::number(COUNT, [&all_decodes[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // Without veto on low-KV d0, decode pool is not surging -> paired.
    let lists_plain = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    let mut req_plain = PlaceRequest::of("m", WorkerLists::Pair(lists_plain));
    req_plain.prompt.tokens = Some(&prompt);
    req_plain.local_overflow = Some(&local_overflow);
    let plain = engine.place(&req_plain).expect("placed");
    assert!(plain.decode.is_some());
    drop(plain);

    // With decode_stalled=[0] on a scoped profile (where vetoes::written clears cx.stalled),
    // pressure accounting must still exclude low-KV d0 and trigger D->P overflow.
    let mut lists_veto = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
    lists_veto.decode_stalled = &[0];
    let mut req_veto = PlaceRequest::of("m", WorkerLists::Pair(lists_veto));
    req_veto.prompt.tokens = Some(&prompt);
    req_veto.local_overflow = Some(&local_overflow);
    let vetoed = engine.place(&req_veto).expect("placed");
    assert!(
        vetoed.decode.is_none(),
        "scoped profile must retain decode_stalled veto for surge detection"
    );
    assert_eq!(vetoed.worker.url(), p0.url());
    drop(vetoed);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_prefill_admission_verdict_overrides_raw_overload_both_ways() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
        tracking::lease::Side,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://verdict-ov-p0:37600", WorkerType::Prefill);
    let d0 = make("grpc://verdict-ov-d0:37610", WorkerType::Decode);
    let all = [Arc::clone(&p0), Arc::clone(&d0)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp(100)),
            (d0.url().to_owned(), load_resp(100)),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "one_req": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }]
                    }
                }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" },
                    "admission": "one_req"
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills),
        PoolRoutingSummary::from_workers(&prefills),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes),
        PoolRoutingSummary::from_workers(&decodes),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes,
    ));
    let classes = PartnerClasses::number(1, [&[0u32][..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = || {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        engine.place(&req).expect("placed")
    };

    // 1. Raw p0.set_overloaded(true) with 0 sent requests: admission verdict Some(false) clears
    // overload and must suppress P->D overflow.
    assert!(p0.set_overloaded(true));
    let mut first = place();
    assert!(
        first.decode.is_some(),
        "admission verdict Some(false) clearing raw overload must stay paired"
    );
    // Dispatch first request so sent.requests reaches limit=1 -> admission verdict becomes Some(true).
    first.sent(Side::Prefill);

    // 2. Raw p0.set_overloaded(false) with load=0 < threshold=4, but admission verdict Some(true)
    // must trigger P->D overflow.
    assert!(p0.set_overloaded(false));
    let second = place();
    assert!(
        second.decode.is_none(),
        "admission verdict Some(true) must trigger P->D overflow even when raw overload is false"
    );
    assert_eq!(second.worker.url(), d0.url());
    drop(second);
    drop(first);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_custom_decode_places_finds_eligible_target_past_pos_32_and_rotates_on_crowding(
) {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");

    // Part 1: 33 custom decode_places where 0..32 exceed ceiling (500 > 450) and pos 32 is eligible (100).
    let p0 = make("grpc://cust-d33-p0:37700", WorkerType::Prefill);
    for _ in 0..4 {
        p0.increment_load();
    }
    let decodes_33: Vec<Arc<dyn Worker>> = (0..33)
        .map(|i| {
            make(
                &format!("grpc://cust-d33-d{i}:{}", 37710 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all_33: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p0))
        .chain(decodes_33.iter().cloned())
        .collect();
    let registry_33 = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all_33 {
        registry_33.register(Arc::clone(w)).unwrap();
    }
    let mut entries_33 = vec![(p0.url().to_owned(), load_resp(100))];
    for (i, w) in decodes_33.iter().enumerate() {
        entries_33.push((
            w.url().to_owned(),
            load_resp(if i < 32 { 500 } else { 100 }),
        ));
    }
    let snap_33 = LoadSnapshot::from_loads_with_sources_for_test(entries_33, |url| {
        all_33.iter().find(|w| w.url() == url).cloned()
    });
    let (feed_33, loads_33) = watch::channel(snap_33);
    let spec_33 =
        AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine_33, task_33) = InProcess::start(
        spec_33,
        WorkerData::of(
            Arc::clone(&registry_33) as Arc<dyn Members>,
            Some(loads_33),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_33 = tokio::spawn(task_33);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decodes_arr: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_33.clone());
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills_arr),
        PoolRoutingSummary::from_workers(&prefills_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills_arr,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes_arr),
        PoolRoutingSummary::from_workers(&decodes_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes_arr,
    ));
    let allowed_33: Vec<u32> = (0..33).collect();
    let classes_33 = PartnerClasses::number(1, [&allowed_33[..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let mut lists_33 = PairLists::of(p_list.lent(), d_list.lent(), &classes_33, &Open);
    lists_33.decode_places = Some(&allowed_33);
    let mut req_33 = PlaceRequest::of("m", WorkerLists::Pair(lists_33));
    req_33.prompt.tokens = Some(&prompt);
    req_33.local_overflow = Some(&local_overflow);
    let picked_33 = engine_33
        .place(&req_33)
        .expect("custom decode_places must find eligible pos 32 past 32 >ceiling decodes");
    assert!(picked_33.decode.is_none());
    assert_eq!(picked_33.worker.url(), decodes_33[32].url());
    drop(picked_33);
    drop(feed_33);
    bg_33.abort();

    // Part 2: 120 decodes (40 outside + 80 inside custom decode_places).
    // (a) Without outside crowding, Step 1 picks lowest-KV pos 115 directly.
    // (b) With 40 lower-KV outside decodes crowding all_targets, Step 2 rotates by seed past pos 71.
    let p1 = make("grpc://cust-d120-p0:37800", WorkerType::Prefill);
    for _ in 0..4 {
        p1.increment_load();
    }
    let decodes_120: Vec<Arc<dyn Worker>> = (0..120)
        .map(|i| {
            make(
                &format!("grpc://cust-d120-d{i}:{}", 37810 + i),
                WorkerType::Decode,
            )
        })
        .collect();
    let all_120: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p1))
        .chain(decodes_120.iter().cloned())
        .collect();
    let registry_120 = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all_120 {
        registry_120.register(Arc::clone(w)).unwrap();
    }
    let mut entries_uncrowded = vec![(p1.url().to_owned(), load_resp(100))];
    for (i, w) in decodes_120.iter().enumerate() {
        let kv = if i < 40 {
            500
        } else if i == 115 {
            100
        } else {
            300
        };
        entries_uncrowded.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap_uncrowded = LoadSnapshot::from_loads_with_sources_for_test(entries_uncrowded, |url| {
        all_120.iter().find(|w| w.url() == url).cloned()
    });
    let (feed_120, loads_120) = watch::channel(snap_uncrowded);
    let spec_120 =
        AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine_120, task_120) = InProcess::start(
        spec_120,
        WorkerData::of(
            Arc::clone(&registry_120) as Arc<dyn Members>,
            Some(loads_120),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_120 = tokio::spawn(task_120);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p1_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);
    let d120_arr: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_120.clone());
    let p1_list = PublishedList::with_summary(
        Arc::clone(&p1_arr),
        PoolRoutingSummary::from_workers(&p1_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &p1_arr,
    ));
    let d120_list = PublishedList::with_summary(
        Arc::clone(&d120_arr),
        PoolRoutingSummary::from_workers(&d120_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &d120_arr,
    ));
    let allowed_80: Vec<u32> = (40..120).collect();
    let all_pos: Vec<u32> = (0..120).collect();
    let classes_120 = PartnerClasses::number(1, [&all_pos[..]]);
    let mut lists_120 = PairLists::of(p1_list.lent(), d120_list.lent(), &classes_120, &Open);
    lists_120.decode_places = Some(&allowed_80);
    let mut req_120 = PlaceRequest::of("m", WorkerLists::Pair(lists_120));
    req_120.prompt.tokens = Some(&prompt);
    req_120.local_overflow = Some(&local_overflow);
    let picked_115 = engine_120
        .place(&req_120)
        .expect("uncrowded 80-worker custom scope picks lowest-KV pos 115");
    assert!(picked_115.decode.is_none());
    assert_eq!(picked_115.worker.url(), decodes_120[115].url());
    drop(picked_115);

    // Crowded (a): 40 outside decodes at KV 50 + 80 allowed decodes where pos 115 has KV 100 and
    // others have KV 200 -> ranked intersection picks lowest-KV pos 115 deterministically.
    let mut entries_crowded = vec![(p1.url().to_owned(), load_resp(100))];
    for (i, w) in decodes_120.iter().enumerate() {
        let kv = if i < 40 {
            50
        } else if i == 115 {
            100
        } else {
            200
        };
        entries_crowded.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap_crowded = LoadSnapshot::from_loads_with_sources_for_test(entries_crowded, |url| {
        all_120.iter().find(|w| w.url() == url).cloned()
    });
    feed_120.send_replace(snap_crowded);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    for _ in 0..8 {
        let p = engine_120
            .place(&req_120)
            .expect("crowded custom scope overflows to lowest-KV allowed pos 115");
        assert!(p.decode.is_none());
        assert_eq!(p.worker.url(), decodes_120[115].url());
    }

    // Crowded (b): 32 outside decodes at KV 50 + 33 allowed decodes (32..65) with ONLY pos 32
    // below the 450 ceiling (KV 100) and 33..65 at KV 500 -> must NEVER skip pos 32 across seeds.
    let mut entries_needle = vec![(p1.url().to_owned(), load_resp(100))];
    for (i, w) in decodes_120.iter().enumerate() {
        let kv = if i < 32 {
            50
        } else if i == 32 {
            100
        } else {
            500
        };
        entries_needle.push((w.url().to_owned(), load_resp(kv)));
    }
    let snap_needle = LoadSnapshot::from_loads_with_sources_for_test(entries_needle, |url| {
        all_120.iter().find(|w| w.url() == url).cloned()
    });
    feed_120.send_replace(snap_needle);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let allowed_needle: Vec<u32> = (32..65).collect();
    let mut lists_needle = PairLists::of(p1_list.lent(), d120_list.lent(), &classes_120, &Open);
    lists_needle.decode_places = Some(&allowed_needle);
    let mut req_needle = PlaceRequest::of("m", WorkerLists::Pair(lists_needle));
    req_needle.prompt.tokens = Some(&prompt);
    req_needle.local_overflow = Some(&local_overflow);
    for _ in 0..64 {
        let p = engine_120
            .place(&req_needle)
            .expect("crowded needle custom scope must always find eligible pos 32");
        assert!(p.decode.is_none());
        assert_eq!(p.worker.url(), decodes_120[32].url());
    }
    drop(feed_120);
    bg_120.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_large_admission_controlled_prefill_pool_overflows_in_o1() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
        tracking::lease::Side,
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
    }

    const PREFILLS: usize = 40;
    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let load_resp = |kv_permille: u16, running: i32| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            num_running_reqs: running,
            ..Default::default()
        }],
        ..Default::default()
    };
    let make_policy = |prefill_limit: u32| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "plans": {{
                    "pd-pair": {{
                        "overflow": {{
                            "prefill_load_threshold": 4,
                            "max_overflow_prompt_tokens": 12288,
                            "decode_kv_ceiling_permille": 450,
                            "decode_surge_kv_threshold_permille": 680,
                            "prefill_kv_ceiling_permille": 650
                        }}
                    }}
                }},
                "profiles": {{ "rr": {{ "filter": ["healthy"], "pick": "round-robin" }} }},
                "admissions": {{
                    "lim": {{
                        "load_limits": {{
                            "prefill": [{{ "limit": {prefill_limit}, "metrics": [{{ "name": "sent.requests" }}] }}],
                            "decode": [{{ "limit": 200, "metrics": [{{ "name": "sent.requests" }}] }}]
                        }}
                    }}
                }},
                "bindings": [
                    {{
                        "match": {{ "model": "*" }},
                        "plan": "pd-pair",
                        "profile": {{ "prefill": "rr", "decode": "rr" }},
                        "admission": "lim"
                    }}
                ]
            }}"#
        ))
        .expect("valid policy")
    };

    let prefills_vec: Vec<Arc<dyn Worker>> = (0..PREFILLS)
        .map(|i| {
            make(
                &format!("grpc://adm40-p{i}:{}", 38000 + i),
                WorkerType::Prefill,
            )
        })
        .collect();
    let d0 = make("grpc://adm40-d0:38100", WorkerType::Decode);
    let all: Vec<Arc<dyn Worker>> = prefills_vec
        .iter()
        .cloned()
        .chain(std::iter::once(Arc::clone(&d0)))
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }

    // Case A & C: limit=100 (admission has room on all 40 prefills).
    let mut entries_sat = Vec::new();
    for w in &prefills_vec {
        entries_sat.push((w.url().to_owned(), load_resp(100, 4)));
    }
    entries_sat.push((d0.url().to_owned(), load_resp(100, 0)));
    let snap_sat = LoadSnapshot::from_loads_with_sources_for_test(entries_sat, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed_a, loads_a) = watch::channel(snap_sat);
    let catalog = StageRegistry::builtin().holding_requests();
    let spec_a = AppliedSpec::validate_in(&make_policy(100), &catalog, &[]).expect("validated");
    let (engine_a, task_a) = InProcess::start(
        spec_a,
        WorkerData::of(
            Arc::clone(&registry) as Arc<dyn Members>,
            Some(loads_a),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_a = tokio::spawn(task_a);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills_arr: Arc<[Arc<dyn Worker>]> = Arc::from(prefills_vec.clone());
    let decodes_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list = PublishedList::with_summary(
        Arc::clone(&prefills_arr),
        PoolRoutingSummary::from_workers(&prefills_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &prefills_arr,
    ));
    let d_list = PublishedList::with_summary(
        Arc::clone(&decodes_arr),
        PoolRoutingSummary::from_workers(&decodes_arr),
    )
    .with_overflow_roster(smg_worker::overflow::PoolOverflowRoster::from_workers(
        &decodes_arr,
    ));
    let classes = PartnerClasses::number(PREFILLS, vec![&[0u32][..]; PREFILLS]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();
    let place = |eng: &'static InProcess| {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        eng.place(&req).expect("placed")
    };

    // Case A: all 40 prefills load-saturated (running=4 >= 4), 1 raw-overloaded, admission has room -> O(1) P->D overflow!
    assert!(prefills_vec[0].set_overloaded(true));
    let pick_a = place(engine_a);
    assert!(
        pick_a.decode.is_none(),
        "40 load-saturated prefills with 1 raw overload flag must still P->D overflow in O(1)"
    );
    assert_eq!(pick_a.worker.url(), d0.url());
    drop(pick_a);

    // Case C: all 40 prefills idle (running=0 < 4) and raw-overloaded, admission has room -> O(1) stays paired!
    let mut entries_idle = Vec::new();
    for w in &prefills_vec {
        assert!(w.set_overloaded(true) || w.is_overloaded());
        entries_idle.push((w.url().to_owned(), load_resp(100, 0)));
    }
    entries_idle.push((d0.url().to_owned(), load_resp(100, 0)));
    let snap_idle = LoadSnapshot::from_loads_with_sources_for_test(entries_idle, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    feed_a.send_replace(Arc::clone(&snap_idle));
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let pick_c = place(engine_a);
    assert!(
        pick_c.decode.is_some(),
        "40 idle raw-overloaded prefills cleared by AllHaveRoom admission must stay paired"
    );
    drop(pick_c);
    drop(feed_a);
    bg_a.abort();

    // Case B: limit=1 on all 40 idle prefills; saturate admission on all 40 -> O(1) AllOverloaded P->D overflow!
    for w in &prefills_vec {
        let _ = w.set_overloaded(false);
    }
    assert!(prefills_vec[0].set_overloaded(true));
    let (feed_b, loads_b) = watch::channel(snap_idle);
    let spec_b = AppliedSpec::validate_in(&make_policy(1), &catalog, &[]).expect("validated");
    let (engine_b, task_b) = InProcess::start(
        spec_b,
        WorkerData::of(
            Arc::clone(&registry) as Arc<dyn Members>,
            Some(loads_b),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_b = tokio::spawn(task_b);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let mut held_leases = Vec::with_capacity(PREFILLS);
    for _ in 0..PREFILLS {
        let mut lease = place(engine_b);
        assert!(
            lease.decode.is_some(),
            "should pair while admission has room"
        );
        lease.sent(Side::Prefill);
        held_leases.push(lease);
    }
    let pick_b = place(engine_b);
    assert!(
        pick_b.decode.is_none(),
        "40 prefills all refused by admission limit must P->D overflow in O(1)"
    );
    assert_eq!(pick_b.worker.url(), d0.url());
    drop(pick_b);
    drop(held_leases);
    drop(feed_b);
    bg_b.abort();
}

#[cfg(feature = "in-process")]
#[test]
fn pd_overflow_missing_snapshot_still_reads_live_in_flight() {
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
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            decision::PairSide,
            framework::{OverflowLookup, PairOverflow, PairPools, Scratch},
            records::{DecisionClock, Live, PoolRecords},
            view::{PoolFacts, RequestFacts},
        },
        stages::StageRegistry,
    };

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://nosnap-p0:38200", WorkerType::Prefill);
    let d0 = make("grpc://nosnap-d0:38201", WorkerType::Decode);
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    registry.register(Arc::clone(&p0)).unwrap();
    registry.register(Arc::clone(&d0)).unwrap();
    for _ in 0..4 {
        p0.increment_load();
    }

    let load_resp = || WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: 0.1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let all = [Arc::clone(&p0), Arc::clone(&d0)];
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp()),
            (d0.url().to_owned(), load_resp()),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let clock = DecisionClock::new();
    let p_workers = [Arc::clone(&p0)];
    let d_workers = [Arc::clone(&d0)];
    let p_records = PoolRecords::new(&p_workers, &spec, &clock);
    let d_records = PoolRecords::new(&d_workers, &spec, &clock);
    let live = Live::of_front(
        spec.engine(),
        &clock,
        std::time::Instant::now(),
        Some(&snap),
        None,
    );
    let mut p_rows = Vec::new();
    let mut d_rows = Vec::new();
    let (prefills, _) = p_records.write(&p_workers, &live, &mut p_rows);
    let (decodes, _) = d_records.write(&d_workers, &live, &mut d_rows);
    for row in prefills.iter_mut().chain(decodes.iter_mut()) {
        row.pair_class = 1;
        row.in_flight = 0;
    }

    // Even with `snapshot: None`, `OverflowLookup::live_in_flight` must still read p0's 4 live
    // in-flight requests and trigger P->D overflow.
    let ov = PairOverflow {
        prefill_overflow: Some(OverflowLookup {
            records: &p_records,
            workers: &p_workers,
            snapshot: None,
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        decode_overflow: Some(OverflowLookup {
            records: &d_records,
            workers: &d_workers,
            snapshot: None,
            retired: false,
            stalled: &[],
            held: &[],
            prefill_verdicts: smg_worker::overflow::PrefillVerdicts::None,
        }),
        ..Default::default()
    };
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 128,
        ..RequestFacts::default()
    };
    let pick = spec
        .engine()
        .decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills,
                decodes,
                overflow: Some(&ov),
                ..PairPools::default()
            },
            &overflow_constraints(),
            &overflow_constraints(),
            &mut Scratch::new(),
        )
        .pick()
        .copied()
        .expect("P->D overflow pick");
    assert_eq!(pick.local_side(), Some(PairSide::Decode));
    assert_eq!(pick.targets.as_slice()[0].position, 0);
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_admission_verdict_seqlock_rejects_inconsistent_transition() {
    use std::{
        cell::RefCell,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
    };

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        overflow::PoolOverflowRoster,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::PoolRoutingSummary,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::{
                admission::set_prefill_restated_after_cas_hook_for_test,
                pair_classes::PartnerClasses,
            },
            InProcess, Members, PairAdmission, PairLists, PlaceRequest, PublishedList, WorkerData,
            WorkerLists,
        },
        stages::StageRegistry,
        tracking::lease::Side,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let pa = make("grpc://seqlock-pa:38300", WorkerType::Prefill);
    let pb = make("grpc://seqlock-pb:38301", WorkerType::Prefill);
    let d0 = make("grpc://seqlock-d0:38302", WorkerType::Decode);
    let all = [Arc::clone(&pa), Arc::clone(&pb), Arc::clone(&d0)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }

    let load_resp = |running: i32| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: 0.1,
            num_running_reqs: running,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = |a_run: i32, b_run: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (pa.url().to_owned(), load_resp(a_run)),
                (pb.url().to_owned(), load_resp(b_run)),
                (d0.url().to_owned(), load_resp(0)),
            ],
            |url| all.iter().find(|w| w.url() == url).cloned(),
        )
    };
    let (feed, loads) = watch::channel(snap(1, 0));

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "one_req": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] }],
                        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }]
                    }
                }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" },
                    "admission": "one_req"
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pa), Arc::clone(&pb)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list = Arc::new(
        PublishedList::with_summary(
            Arc::clone(&prefills),
            PoolRoutingSummary::from_workers(&prefills),
        )
        .with_overflow_roster(PoolOverflowRoster::from_workers(&prefills)),
    );
    let d_list = Arc::new(
        PublishedList::with_summary(
            Arc::clone(&decodes),
            PoolRoutingSummary::from_workers(&decodes),
        )
        .with_overflow_roster(PoolOverflowRoster::from_workers(&decodes)),
    );
    let classes = Arc::new(PartnerClasses::number(2, [&[0u32][..], &[0u32][..]]));
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // First placement staffs admission (A is refused via running=1, B is open -> picks B).
    {
        let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&local_overflow);
        let lease = engine.place(&req).expect("initial placement on open B");
        assert_eq!(lease.worker.url(), pb.url());
        assert!(lease.decode.is_some());
    }

    // Pause A's release right after its CAS clears A's overload mark and before `moved_over` runs:
    // mark B refused so `prefill_room` drops to 0 while A is already open. The seqlock must force
    // `PrefillVerdicts::Mixed` so placement stays paired on A instead of falsely overflowing.
    let hook_ran = Arc::new(AtomicBool::new(false));
    let saw_paired = Arc::new(AtomicBool::new(false));
    std::thread_local! {
        static HOOK_CTX: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }
    let p_list_h = Arc::clone(&p_list);
    let d_list_h = Arc::clone(&d_list);
    let classes_h = Arc::clone(&classes);
    let pa_url = pa.url().to_owned();
    let hook_ran_h = Arc::clone(&hook_ran);
    let saw_paired_h = Arc::clone(&saw_paired);
    HOOK_CTX.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let prompt_h = [7u32; 8];
            let ov_h = crate::engine::LocalOverflow::default();
            // Place on B specifically (`prefill_places = Some(&[1])`) and dispatch to mark B refused.
            let mut lists_b = PairLists::of(p_list_h.lent(), d_list_h.lent(), &classes_h, &Open);
            lists_b.prefill_places = Some(&[1]);
            let mut req_b = PlaceRequest::of("m", WorkerLists::Pair(lists_b));
            req_b.prompt.tokens = Some(&prompt_h);
            let mut lease_b = engine.place(&req_b).expect("pick B before marking over");
            lease_b.sent(Side::Prefill);

            // Now `prefill_room == 0` while A is open and its `PrefillVerdictMove` is active.
            let lists_h = PairLists::of(p_list_h.lent(), d_list_h.lent(), &classes_h, &Open);
            let mut req_h = PlaceRequest::of("m", WorkerLists::Pair(lists_h));
            req_h.prompt.tokens = Some(&prompt_h);
            req_h.local_overflow = Some(&ov_h);
            let placed = engine.place(&req_h).expect("mid-transition placement");
            if placed.decode.is_some() && placed.worker.url() == pa_url {
                saw_paired_h.store(true, Ordering::SeqCst);
            }
            hook_ran_h.store(true, Ordering::SeqCst);
            drop(placed);
            drop(lease_b);
        }));
    });
    set_prefill_restated_after_cas_hook_for_test(Some(|| {
        HOOK_CTX.with(|slot| {
            if let Some(f) = slot.borrow_mut().take() {
                f();
            }
        });
    }));

    // Run `reported` directly on the current thread so the thread-local hook intercepts A's release.
    let cleared = snap(0, 0);
    engine.reported(&cleared, std::time::Instant::now());
    set_prefill_restated_after_cas_hook_for_test(None);
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "after-CAS hook must have fired during A's restate"
    );
    assert!(
        saw_paired.load(Ordering::SeqCst),
        "seqlock must return Mixed during inconsistent A+B transition so placement stays paired on A"
    );
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_panicking_custom_worker_in_sync_does_not_kill_background_task() {
    use std::sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    };

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        overflow::PoolOverflowRoster,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::PoolRoutingSummary,
        test_support::{no_health_check, panicking_reads, PANIC_URL},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, Members, PairAdmission, PairLists,
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let panic_mask = Arc::new(AtomicU8::new(0));
    let flaky_base = make("grpc://flaky-p0:38400", WorkerType::Prefill);
    let flaky_p = panicking_reads(Arc::clone(&flaky_base), Arc::clone(&panic_mask));
    let healthy_p = make("grpc://survive-p0:38401", WorkerType::Prefill);
    let healthy_d = make("grpc://survive-d0:38402", WorkerType::Decode);
    for _ in 0..4 {
        healthy_p.increment_load();
    }
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&healthy_p)).unwrap();
    registry.register(Arc::clone(&healthy_d)).unwrap();

    let load_resp = |kv_permille: u16| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: f64::from(kv_permille) / 1000.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = |d_kv: u16| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (flaky_base.url().to_owned(), load_resp(100)),
                (healthy_p.url().to_owned(), load_resp(100)),
                (healthy_d.url().to_owned(), load_resp(d_kv)),
            ],
            |url| {
                if url == flaky_base.url() {
                    Some(Arc::clone(&flaky_p))
                } else if url == healthy_p.url() {
                    Some(Arc::clone(&healthy_p))
                } else if url == healthy_d.url() {
                    Some(Arc::clone(&healthy_d))
                } else {
                    None
                }
            },
        )
    };
    let (feed, loads) = watch::channel(snap(500));

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let flaky_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&flaky_p)]);
    let healthy_p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&healthy_p)]);
    let healthy_d_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&healthy_d)]);
    let flaky_list = PublishedList::with_summary(Arc::clone(&flaky_arr), None)
        .with_overflow_roster(PoolOverflowRoster::from_workers(&flaky_arr));
    let healthy_p_list = PublishedList::with_summary(
        Arc::clone(&healthy_p_arr),
        PoolRoutingSummary::from_workers(&healthy_p_arr),
    )
    .with_overflow_roster(PoolOverflowRoster::from_workers(&healthy_p_arr));
    let healthy_d_list = PublishedList::with_summary(
        Arc::clone(&healthy_d_arr),
        PoolRoutingSummary::from_workers(&healthy_d_arr),
    )
    .with_overflow_roster(PoolOverflowRoster::from_workers(&healthy_d_arr));
    let classes = PartnerClasses::number(1, [&[0u32][..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // Register both pools with `InProcess` via initial placements.
    let mut r_flaky = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            flaky_list.lent(),
            healthy_d_list.lent(),
            &classes,
            &Open,
        )),
    );
    r_flaky.prompt.tokens = Some(&prompt);
    r_flaky.local_overflow = Some(&local_overflow);
    let _ = engine.place(&r_flaky);

    let mut r_healthy = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            healthy_p_list.lent(),
            healthy_d_list.lent(),
            &classes,
            &Open,
        )),
    );
    r_healthy.prompt.tokens = Some(&prompt);
    r_healthy.local_overflow = Some(&local_overflow);
    let before = engine.place(&r_healthy).expect("initial healthy place");
    assert!(before.decode.is_some(), "d0 at KV 500 > 450 stays paired");
    drop(before);

    // Build the next snapshot before arming the panic on flaky_p, then push it so the background
    // task hits the panic inside `sync_overflow_pools` while updating healthy_d's KV from 500 to 100.
    let next_snap = snap(100);
    panic_mask.store(PANIC_URL, Ordering::Release);
    feed.send_replace(next_snap);
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert!(
        engine.upkeep_faults() >= 1,
        "caught worker panic in sync_overflow_pools must count as an upkeep fault"
    );
    assert!(
        !bg.is_finished(),
        "background engine task must survive a panicking custom worker"
    );
    let after = engine
        .place(&r_healthy)
        .expect("healthy pool still receives updated loads after isolated panic");
    assert!(
        after.decode.is_none(),
        "healthy pool must observe d0 KV 100 and P->D overflow after flaky pool panicked"
    );
    assert_eq!(after.worker.url(), healthy_d.url());
    drop(after);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_opt_out_and_rostered_cold_placement_lock_no_runtime_summaries() {
    use std::sync::Arc;

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        overflow::PoolOverflowRoster,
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make("grpc://cold-opt-p0:38500", WorkerType::Prefill);
    let d0 = make("grpc://cold-opt-d0:38501", WorkerType::Decode);
    for _ in 0..4 {
        p0.increment_load();
    }
    let all = [Arc::clone(&p0), Arc::clone(&d0)];
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in &all {
        registry.register(Arc::clone(w)).unwrap();
    }
    let load_resp = || WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            token_usage: 0.1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (p0.url().to_owned(), load_resp()),
            (d0.url().to_owned(), load_resp()),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (feed, loads) = watch::channel(snap);
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let d_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list_plain =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list_plain =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr));
    let p_list_rostered =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr))
            .with_overflow_roster(PoolOverflowRoster::from_workers(&p_arr));
    let d_list_rostered =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr))
            .with_overflow_roster(PoolOverflowRoster::from_workers(&d_arr));
    let classes = PartnerClasses::number(1, [&[0u32][..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // Hold both workers' routing_summaries locks: cold opt-out and rostered cold opt-in placements
    // must avoid touching routing_summaries while the rostered opt-in still P->D overflows.
    let p_rt = p0.runtime_state().expect("p0 runtime");
    let d_rt = d0.runtime_state().expect("d0 runtime");
    let _g_p = p_rt.lock_routing_summaries_for_test();
    let _g_d = d_rt.lock_routing_summaries_for_test();

    let mut req_opt_out = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            p_list_plain.lent(),
            d_list_plain.lent(),
            &classes,
            &Open,
        )),
    );
    req_opt_out.prompt.tokens = Some(&prompt);
    let opt_out = engine
        .place(&req_opt_out)
        .expect("cold opt-out placement must not acquire routing_summaries locks");
    assert!(opt_out.decode.is_some());
    drop(opt_out);

    let mut req_opt_in = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            p_list_rostered.lent(),
            d_list_rostered.lent(),
            &classes,
            &Open,
        )),
    );
    req_opt_in.prompt.tokens = Some(&prompt);
    req_opt_in.local_overflow = Some(&local_overflow);
    let opt_in = engine
        .place(&req_opt_in)
        .expect("cold opt-in placement on rostered list must not acquire routing_summaries locks");
    assert!(opt_in.decode.is_none());
    assert_eq!(opt_in.worker.url(), d0.url());
    drop(opt_in);
    drop(_g_d);
    drop(_g_p);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_custom_scope_stalled_ranked_and_bounded_fallback() {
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
        runtime::{PoolRoutingSummary, StallReason},
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, Members, PairAdmission, PairLists,
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec_a = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let spec_c = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");

    // Case A & B: 33 allowed overflow-capable decodes below ceiling.
    let p0 = make_worker("grpc://ov-cstall-p0:39800", WorkerType::Prefill);
    for _ in 0..4 {
        p0.increment_load();
    }
    let decodes_a: Vec<Arc<dyn Worker>> = (0..33)
        .map(|i| make_worker(&format!("grpc://ov-cstall-d{i}:39801"), WorkerType::Decode))
        .collect();
    for d in &decodes_a[..32] {
        assert!(d.set_stall(Some(StallReason::Unreachable)));
    }
    let registry_a = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry_a.register(Arc::clone(&p0)).unwrap();
    for d in &decodes_a {
        registry_a.register(Arc::clone(d)).unwrap();
    }
    let mut entries_a = vec![(
        p0.url().to_owned(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: 0.1,
                ..Default::default()
            }],
            ..Default::default()
        },
    )];
    for (i, d) in decodes_a.iter().enumerate() {
        entries_a.push((
            d.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: if i < 32 { 0.05 } else { 0.25 },
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
    }
    let all_a: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p0))
        .chain(decodes_a.iter().cloned())
        .collect();
    let snap_a = LoadSnapshot::from_loads_with_sources_for_test(entries_a, |url| {
        all_a.iter().find(|w| w.url() == url).cloned()
    });
    let (feed_a, loads_a) = watch::channel(snap_a);
    let (engine_a, task_a) = InProcess::start(
        spec_a,
        WorkerData::of(
            Arc::clone(&registry_a) as Arc<dyn Members>,
            Some(loads_a),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_a = tokio::spawn(task_a);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let d_arr: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_a.as_slice());
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr));
    let allowed_33: Vec<u32> = (0..33u32).collect();
    let classes_a = PartnerClasses::number(33, [allowed_33.as_slice()]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // Case A: 32 lower-KV stalled decodes cost scans, not probes, so the ranked walk itself
    // reaches healthy decode 32.
    let mut lists_a = PairLists::of(p_list.lent(), d_list.lent(), &classes_a, &Open);
    lists_a.decode_places = Some(&allowed_33);
    let mut req_a = PlaceRequest::of("m", WorkerLists::Pair(lists_a));
    req_a.prompt.tokens = Some(&prompt);
    req_a.local_overflow = Some(&local_overflow);
    let lease_a = engine_a.place(&req_a).expect("case A placement");
    assert!(lease_a.decode.is_none());
    assert_eq!(
        lease_a.worker.url(),
        decodes_a[32].url(),
        "stalled lower-KV workers must not hide the healthy 33rd destination"
    );
    drop(lease_a);

    // Case B: all 33 decodes healthy in a refreshed snapshot so 0..32 fill all 32 ranked probes,
    // while request-specific `admits` rejects 0..32 -> bounded rotating fallback reaches decode 32.
    for d in &decodes_a[..32] {
        assert!(d.set_stall(None));
    }
    let mut entries_b = vec![(
        p0.url().to_owned(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: 0.1,
                ..Default::default()
            }],
            ..Default::default()
        },
    )];
    for (i, d) in decodes_a.iter().enumerate() {
        entries_b.push((
            d.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: if i < 32 { 0.06 } else { 0.25 },
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
    }
    let snap_b = LoadSnapshot::from_loads_with_sources_for_test(entries_b, |url| {
        all_a.iter().find(|w| w.url() == url).cloned()
    });
    feed_a.send_replace(snap_b);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let only_last_url = decodes_a[32].url().to_owned();
    let admits_last = |w: &dyn Worker| w.url() == only_last_url;
    let ov_admits = crate::engine::LocalOverflow {
        admits: Some(&admits_last),
        ..Default::default()
    };
    let mut hit_b = false;
    for _ in 0..64 {
        let mut lists_b = PairLists::of(p_list.lent(), d_list.lent(), &classes_a, &Open);
        lists_b.decode_places = Some(&allowed_33);
        let mut req_b = PlaceRequest::of("m", WorkerLists::Pair(lists_b));
        req_b.prompt.tokens = Some(&prompt);
        req_b.local_overflow = Some(&ov_admits);
        let lease_b = engine_a.place(&req_b).expect("case B placement");
        if lease_b.decode.is_none() && lease_b.worker.url() == decodes_a[32].url() {
            hit_b = true;
            break;
        }
    }
    assert!(
        hit_b,
        "bounded rotating fallback must still reach the 33rd eligible worker when request-specific checks reject all 32 ranked probes"
    );

    // Case B2: unrestricted exact scope (`decode_places: None`) with 32 low-KV healthy workers
    // rejected by `admits` must also reach the 33rd admissible worker via its reserved tail budget.
    let mut hit_b2 = false;
    for _ in 0..64 {
        let lists_b2 = PairLists::of(p_list.lent(), d_list.lent(), &classes_a, &Open);
        let mut req_b2 = PlaceRequest::of("m", WorkerLists::Pair(lists_b2));
        req_b2.prompt.tokens = Some(&prompt);
        req_b2.local_overflow = Some(&ov_admits);
        let lease_b2 = engine_a.place(&req_b2).expect("case B2 placement");
        if lease_b2.decode.is_none() && lease_b2.worker.url() == decodes_a[32].url() {
            hit_b2 = true;
            break;
        }
    }
    assert!(
        hit_b2,
        "unrestricted exact scope must reserve rotating fallback budget so the 33rd admissible target is reachable"
    );
    drop(feed_a);
    bg_a.abort();

    // Case C: 200 low-KV outside decodes + 40 allowed decodes (39 above ceiling, 1 needle at 200).
    // Ranked scan stops at 4 * MAX_OVERFLOW_PROBES (128), and bounded rotating fallback reaches the needle.
    let p0_c = make_worker("grpc://ov-cbig-p0:39809", WorkerType::Prefill);
    for _ in 0..4 {
        p0_c.increment_load();
    }
    let decodes_c: Vec<Arc<dyn Worker>> = (0..240)
        .map(|i| make_worker(&format!("grpc://ov-cbig-d{i}:39810"), WorkerType::Decode))
        .collect();
    let registry_c = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry_c.register(Arc::clone(&p0_c)).unwrap();
    for d in &decodes_c {
        registry_c.register(Arc::clone(d)).unwrap();
    }
    let mut entries_c = vec![(
        p0_c.url().to_owned(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: 0.1,
                ..Default::default()
            }],
            ..Default::default()
        },
    )];
    for (i, d) in decodes_c.iter().enumerate() {
        let kv = if i < 200 {
            0.10
        } else if i == 239 {
            0.20
        } else {
            0.55
        };
        entries_c.push((
            d.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: kv,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
    }
    let all_c: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p0_c))
        .chain(decodes_c.iter().cloned())
        .collect();
    let snap_c = LoadSnapshot::from_loads_with_sources_for_test(entries_c, |url| {
        all_c.iter().find(|w| w.url() == url).cloned()
    });
    let (feed_c, loads_c) = watch::channel(snap_c);
    let (engine_c, task_c) = InProcess::start(
        spec_c,
        WorkerData::of(
            Arc::clone(&registry_c) as Arc<dyn Members>,
            Some(loads_c),
            None,
        ),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg_c = tokio::spawn(task_c);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p_arr_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0_c)]);
    let p_list_c = PublishedList::with_summary(
        Arc::clone(&p_arr_c),
        PoolRoutingSummary::from_workers(&p_arr_c),
    );
    let d_arr_c: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_c.as_slice());
    let d_list_c = PublishedList::with_summary(
        Arc::clone(&d_arr_c),
        PoolRoutingSummary::from_workers(&d_arr_c),
    );
    let all_240: Vec<u32> = (0..240u32).collect();
    let allowed_40: Vec<u32> = (200..240u32).collect();
    let classes_c = PartnerClasses::number(240, [all_240.as_slice()]);
    let mut hit_c = false;
    for _ in 0..64 {
        reset_ranked_overflow_scans_for_test();
        let mut lists_c = PairLists::of(p_list_c.lent(), d_list_c.lent(), &classes_c, &Open);
        lists_c.decode_places = Some(&allowed_40);
        let mut req_c = PlaceRequest::of("m", WorkerLists::Pair(lists_c));
        req_c.prompt.tokens = Some(&prompt);
        req_c.local_overflow = Some(&local_overflow);
        let lease_c = engine_c.place(&req_c).expect("case C placement");
        let scans = ranked_overflow_scans_for_test();
        assert!(
            scans > 0 && scans <= MAX_RANKED_SCANS_FOR_TEST,
            "ranked walk must stay capped at MAX_RANKED_SCANS (got {scans})"
        );
        if lease_c.decode.is_none() && lease_c.worker.url() == decodes_c[239].url() {
            hit_c = true;
            break;
        }
    }
    assert!(
        hit_c,
        "needle behind >128 low-KV outsiders must remain reachable via bounded rotating fallback"
    );
    drop(feed_c);
    bg_c.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_plain_published_list_retains_indexed_surge_past_32_workers() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let p0 = make_worker("grpc://ov-plain-p0:39820", WorkerType::Prefill);
    let decodes: Vec<Arc<dyn Worker>> = (0..33)
        .map(|i| make_worker(&format!("grpc://ov-plain-d{i}:39821"), WorkerType::Decode))
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&p0)).unwrap();
    for d in &decodes {
        registry.register(Arc::clone(d)).unwrap();
    }
    let mut entries = vec![(
        p0.url().to_owned(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: 0.1,
                ..Default::default()
            }],
            ..Default::default()
        },
    )];
    for d in &decodes {
        entries.push((
            d.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: 0.80,
                    num_running_reqs: 1,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
    }
    let all: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p0))
        .chain(decodes.iter().cloned())
        .collect();
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    // Ordinary PublishedList::with_summary (no manual with_overflow_roster) must build the roster
    // during list publication, never locking runtime summary lists on the first opted-in placement.
    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let d_arr: Arc<[Arc<dyn Worker>]> = Arc::from(decodes.as_slice());
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr));
    assert!(p_list.overflow_roster().is_some());
    assert!(d_list.overflow_roster().is_some());
    let runtimes: Vec<_> = std::iter::once(&p0)
        .chain(decodes.iter())
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    let rt_guards: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.lock_routing_summaries_for_test())
        .collect();
    let all_33: Vec<u32> = (0..33u32).collect();
    let classes = PartnerClasses::number(33, [all_33.as_slice()]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    let mut req = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open)),
    );
    req.prompt.tokens = Some(&prompt);
    req.local_overflow = Some(&local_overflow);
    let lease = engine.place(&req).expect("plain list D->P surge");
    drop(rt_guards);
    assert!(
        lease.decode.is_none() && lease.worker.url() == p0.url(),
        "33 surging decodes on ordinary PublishedList must still trigger indexed D->P overflow"
    );
    drop(lease);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_unchanged_admission_refresh_preserves_all_overloaded_verdict() {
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
            framework::{
                admission::{
                    prefill_unchanged_remarks_for_test, prefill_verdict_moves_for_test,
                    reset_prefill_unchanged_remarks_for_test, reset_prefill_verdict_moves_for_test,
                },
                pair_classes::PartnerClasses,
            },
            InProcess, Members, PairAdmission, PairLists, PlaceRequest, PublishedList, WorkerData,
            WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let prefills: Vec<Arc<dyn Worker>> = (0..33)
        .map(|i| make_worker(&format!("grpc://ov-adm33-p{i}:39830"), WorkerType::Prefill))
        .collect();
    let d0 = make_worker("grpc://ov-adm33-d0:39831", WorkerType::Decode);
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for p in &prefills {
        registry.register(Arc::clone(p)).unwrap();
    }
    registry.register(Arc::clone(&d0)).unwrap();

    let base_at = std::time::Instant::now();
    let build_entries = |sampled_at: std::time::Instant| {
        let mut entries: Vec<(String, WorkerLoadResponse)> = prefills
            .iter()
            .map(|p| {
                (
                    p.url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        sampled_at: Some(sampled_at),
                        loads: vec![SchedulerLoadSnapshot {
                            token_usage: 0.1,
                            num_running_reqs: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )
            })
            .collect();
        entries.push((
            d0.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                sampled_at: Some(sampled_at),
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: 0.1,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
        entries
    };
    let all: Vec<Arc<dyn Worker>> = prefills
        .iter()
        .cloned()
        .chain(std::iter::once(Arc::clone(&d0)))
        .collect();
    let snap = LoadSnapshot::from_loads_with_sources_for_test(build_entries(base_at), |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(Arc::clone(&snap));

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "one_req": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] }],
                        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }]
                    }
                }
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" },
                    "admission": "one_req"
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated");
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from(prefills.as_slice());
    let d_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr));
    let classes = PartnerClasses::number(33, vec![&[0u32][..]; 33]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // First placement staffs admission and reports all 33 prefills refused -> P->D overflow.
    let mut req = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(p_list.lent(), d_list.lent(), &classes, &Open)),
    );
    req.prompt.tokens = Some(&prompt);
    req.local_overflow = Some(&local_overflow);
    let lease1 = engine.place(&req).expect("initial P->D overflow");
    assert!(lease1.decode.is_none() && lease1.worker.url() == d0.url());
    drop(lease1);

    // Newer publication with identical counts must execute `remark`'s unchanged-mark CAS path
    // across all 33 prefills without opening any verdict transition.
    let snap2 = LoadSnapshot::from_loads_with_sources_for_test(
        build_entries(base_at + Duration::from_millis(10)),
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    reset_prefill_verdict_moves_for_test();
    reset_prefill_unchanged_remarks_for_test();
    engine.reported(&snap2, std::time::Instant::now());
    assert_eq!(
        prefill_unchanged_remarks_for_test(),
        33,
        "newer publication with identical counts must exercise remark's unchanged-mark branch"
    );
    assert_eq!(
        prefill_verdict_moves_for_test(),
        0,
        "unchanged restated refresh must not bump prefill_verdict_seq"
    );

    let lease2 = engine.place(&req).expect("post-refresh P->D overflow");
    assert!(lease2.decode.is_none() && lease2.worker.url() == d0.url());
    drop(lease2);
    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_probes_full_32_ranked_prefix_and_exhausts_32_worker_custom_scope() {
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
            PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");

    // 1. Exact scope with 40 ranked targets: rejecting ranks 0..24 must deterministically pick the
    //    lowest-KV admissible worker (rank 24), and rejecting 0..31 must always reach rank 31.
    let p0 = make_worker("grpc://ov-r32-p0:39900", WorkerType::Prefill);
    for _ in 0..4 {
        p0.increment_load();
    }
    let decodes_40: Vec<Arc<dyn Worker>> = (0..40)
        .map(|i| make_worker(&format!("grpc://ov-r32-d{i}:39901"), WorkerType::Decode))
        .collect();
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&p0)).unwrap();
    for d in &decodes_40 {
        registry.register(Arc::clone(d)).unwrap();
    }
    let mut entries = vec![(
        p0.url().to_owned(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: 0.1,
                ..Default::default()
            }],
            ..Default::default()
        },
    )];
    for (i, d) in decodes_40.iter().enumerate() {
        entries.push((
            d.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    token_usage: 0.01 + (i as f64) * 0.005,
                    ..Default::default()
                }],
                ..Default::default()
            },
        ));
    }
    let all: Vec<Arc<dyn Worker>> = std::iter::once(Arc::clone(&p0))
        .chain(decodes_40.iter().cloned())
        .collect();
    let snap = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        all.iter().find(|w| w.url() == url).cloned()
    });
    let (feed, loads) = watch::channel(snap);
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let d_arr_40: Arc<[Arc<dyn Worker>]> = Arc::from(decodes_40.as_slice());
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list_40 = PublishedList::with_summary(
        Arc::clone(&d_arr_40),
        PoolRoutingSummary::from_workers(&d_arr_40),
    );
    let all_40: Vec<u32> = (0..40u32).collect();
    let classes_40 = PartnerClasses::number(40, [all_40.as_slice()]);
    let prompt = [7u32; 8];

    // Ranks 24..40 admitted: every request must pick rank 24 (lowest KV in 25..32).
    let d24_url = decodes_40[24].url().to_owned();
    let d31_url = decodes_40[31].url().to_owned();
    let admits_from_24 = |w: &dyn Worker| w.url() == d24_url || w.url() == d31_url;
    let ov_from_24 = crate::engine::LocalOverflow {
        admits: Some(&admits_from_24),
        ..Default::default()
    };
    for _ in 0..16 {
        let lists = PairLists::of(p_list.lent(), d_list_40.lent(), &classes_40, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&ov_from_24);
        let lease = engine.place(&req).expect("rank 24 placement");
        assert!(lease.decode.is_none());
        assert_eq!(lease.worker.url(), d24_url);
    }

    // Only rank 31 (32nd ranked target) admitted: every request must reach rank 31.
    let admits_31 = |w: &dyn Worker| w.url() == d31_url;
    let ov_31 = crate::engine::LocalOverflow {
        admits: Some(&admits_31),
        ..Default::default()
    };
    for _ in 0..16 {
        let lists = PairLists::of(p_list.lent(), d_list_40.lent(), &classes_40, &Open);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&ov_31);
        let lease = engine.place(&req).expect("rank 31 placement");
        assert!(lease.decode.is_none());
        assert_eq!(lease.worker.url(), d31_url);
    }

    // 2. Custom scope of exactly 32 low-KV decodes with only position 31 admitted must exhaust all
    //    32 positions deterministically, including seed 0.
    let d_arr_32: Arc<[Arc<dyn Worker>]> = Arc::from(&decodes_40[..32]);
    let d_list_32 = PublishedList::with_summary(
        Arc::clone(&d_arr_32),
        PoolRoutingSummary::from_workers(&d_arr_32),
    );
    let allowed_32: Vec<u32> = (0..32u32).collect();
    let classes_32 = PartnerClasses::number(32, [allowed_32.as_slice()]);
    for _ in 0..16 {
        let mut lists = PairLists::of(p_list.lent(), d_list_32.lent(), &classes_32, &Open);
        lists.decode_places = Some(&allowed_32);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&ov_31);
        let lease = engine.place(&req).expect("custom 32 placement");
        assert!(lease.decode.is_none());
        assert_eq!(
            lease.worker.url(),
            d31_url,
            "32-position custom scope must always reach position 31"
        );
    }

    // 3. Custom scope of 33 decodes with 0..31 rejected and only position 32 admitted must skip
    //    previously probed 0..31 and reach position 32 deterministically on the first attempt.
    let d_arr_33: Arc<[Arc<dyn Worker>]> = Arc::from(&decodes_40[..33]);
    let d_list_33 = PublishedList::with_summary(
        Arc::clone(&d_arr_33),
        PoolRoutingSummary::from_workers(&d_arr_33),
    );
    let allowed_33: Vec<u32> = (0..33u32).collect();
    let classes_33 = PartnerClasses::number(33, [allowed_33.as_slice()]);
    let d32_url = decodes_40[32].url().to_owned();
    let admits_32 = |w: &dyn Worker| w.url() == d32_url;
    let ov_32 = crate::engine::LocalOverflow {
        admits: Some(&admits_32),
        ..Default::default()
    };
    for _ in 0..8 {
        let mut lists = PairLists::of(p_list.lent(), d_list_33.lent(), &classes_33, &Open);
        lists.decode_places = Some(&allowed_33);
        let mut req = PlaceRequest::of("m", WorkerLists::Pair(lists));
        req.prompt.tokens = Some(&prompt);
        req.local_overflow = Some(&ov_32);
        let lease = engine.place(&req).expect("custom 33 placement");
        assert!(lease.decode.is_none());
        assert_eq!(
            lease.worker.url(),
            d32_url,
            "custom scope fallback must skip already-probed 0..31 and reach position 32"
        );
    }

    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn pd_overflow_reordered_list_validates_summary_and_explicit_roster() {
    use std::sync::Arc;

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        overflow::PoolOverflowRoster,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::PoolRoutingSummary,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };
    use tokio::sync::watch;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::pair_classes::PartnerClasses, InProcess, LentList, ListCell, Members,
            PairAdmission, PairLists, PlaceRequest, PublishedList, WorkerData, WorkerLists,
        },
        stages::StageRegistry,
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
    }

    let make_worker = |url: &str, kind: WorkerType, capable: bool| -> Arc<dyn Worker> {
        let mut b = <BasicWorkerBuilder>::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check());
        if capable {
            b = b.label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true");
        }
        Arc::new(b.build())
    };
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 4,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");

    let p0 = make_worker("grpc://ov-reord-p0:39910", WorkerType::Prefill, false);
    for _ in 0..4 {
        p0.increment_load();
    }
    let d_a = make_worker("grpc://ov-reord-da:39911", WorkerType::Decode, false);
    let d_b = make_worker("grpc://ov-reord-db:39912", WorkerType::Decode, true);
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    for w in [&p0, &d_a, &d_b] {
        registry.register(Arc::clone(w)).unwrap();
    }
    let all = [Arc::clone(&p0), Arc::clone(&d_a), Arc::clone(&d_b)];
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                p0.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: 0.1,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                d_a.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: 0.05,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                d_b.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: 0.10,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
        ],
        |url| all.iter().find(|w| w.url() == url).cloned(),
    );
    let (feed, loads) = watch::channel(snap);
    let (engine, task) = InProcess::start(
        spec,
        WorkerData::of(Arc::clone(&registry) as Arc<dyn Members>, Some(loads), None),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "drives InProcess background task for the duration of this test"
    )]
    let bg = tokio::spawn(task);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    // Summary built over [A, B], list published in reordered [B, A].
    let d_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d_a), Arc::clone(&d_b)]);
    let d_ba: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d_b), Arc::clone(&d_a)]);
    let summary_ab = PoolRoutingSummary::from_workers(&d_ab).expect("summary over [A, B]");
    let roster_ab = PoolOverflowRoster::from_workers(&d_ab).expect("roster over [A, B]");

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let classes = PartnerClasses::number(2, [&[0u32, 1u32][..]]);
    let prompt = [7u32; 8];
    let local_overflow = crate::engine::LocalOverflow::default();

    // (a) PublishedList::with_summary rebuilds a matching positional roster at publication.
    let d_pub_ba = PublishedList::with_summary(Arc::clone(&d_ba), Some(Arc::clone(&summary_ab)));
    assert!(
        d_pub_ba.overflow_roster().is_some_and(|r| r.covers(&d_ba)),
        "PublishedList must rebuild mismatched summary roster to match list order"
    );
    let mut req_a = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            p_list.lent(),
            d_pub_ba.lent(),
            &classes,
            &Open,
        )),
    );
    req_a.prompt.tokens = Some(&prompt);
    req_a.local_overflow = Some(&local_overflow);
    let lease_a = engine.place(&req_a).expect("reordered PublishedList pick");
    assert!(lease_a.decode.is_none());
    assert_eq!(lease_a.worker.url(), d_b.url());
    drop(lease_a);

    // (b) Explicit mismatched roster passed to PublishedList::with_overflow_roster is rejected.
    let d_rejected = PublishedList::new(Arc::clone(&d_ba)).with_overflow_roster(Some(roster_ab));
    assert!(d_rejected.overflow_roster().is_none());

    // (c) Raw ListCell::with_summary over [A, B] lent with [B, A] rejects mismatched roster in made_of.
    let raw_cell = ListCell::with_summary(Some(summary_ab));
    let mut req_c = PlaceRequest::of(
        "m",
        WorkerLists::Pair(PairLists::of(
            p_list.lent(),
            LentList::of(&d_ba, &raw_cell),
            &classes,
            &Open,
        )),
    );
    req_c.prompt.tokens = Some(&prompt);
    req_c.local_overflow = Some(&local_overflow);
    let lease_c = engine.place(&req_c).expect("raw ListCell reordered pick");
    assert!(lease_c.decode.is_none());
    assert_eq!(lease_c.worker.url(), d_b.url());
    drop(lease_c);

    drop(feed);
    bg.abort();
}

#[cfg(feature = "in-process")]
#[test]
fn pd_overflow_retired_pressure_snapshot_retries_coherently_on_large_pool() {
    use std::{
        cell::RefCell,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::Instant,
    };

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

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            framework::{pair_classes::PartnerClasses, set_before_pd_overflow_hook_for_test},
            InProcess, PairAdmission, PairLists, PublishedList, Request,
        },
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct CountingOpen {
        cap_calls: AtomicUsize,
        room_calls: AtomicUsize,
    }
    impl PairAdmission for CountingOpen {
        fn has_capacity(&self, _: usize) -> bool {
            self.cap_calls.fetch_add(1, Ordering::Relaxed);
            true
        }
        fn has_room(&self, _: usize) -> bool {
            self.room_calls.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    let make_worker = |url: &str, kind: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    };
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 20,
                        "max_overflow_prompt_tokens": 12288,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "rr", "decode": "rr" }
                }
            ]
        }"#,
    )
    .expect("valid policy");
    let spec = AppliedSpec::validate_in(&doc, &StageRegistry::builtin(), &[]).expect("validated");
    let engine = InProcess::new(spec);

    let p0 = make_worker("grpc://ov-ret-p0:39920", WorkerType::Prefill);
    let p1 = make_worker("grpc://ov-ret-p1:39922", WorkerType::Prefill);
    let decodes: Vec<Arc<dyn Worker>> = (0..33)
        .map(|i| make_worker(&format!("grpc://ov-ret-d{i}:39921"), WorkerType::Decode))
        .collect();
    let all_workers: Vec<Arc<dyn Worker>> = [Arc::clone(&p0), Arc::clone(&p1)]
        .into_iter()
        .chain(decodes.iter().cloned())
        .collect();
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    for w in &all_workers {
        registry.register(Arc::clone(w)).unwrap();
    }
    let make_surging = |step: usize| -> Arc<LoadSnapshot> {
        // Flip lower-KV prefill from p0 (step 0) to p1 (step 9) to prove retry is coherent on gen9.
        let (p0_kv, p1_kv) = if step == 0 {
            (0.10, 0.30)
        } else {
            (0.30, 0.10)
        };
        let mut entries = vec![
            (
                p0.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: p0_kv,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                p1.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: p1_kv,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
        ];
        for d in &decodes {
            entries.push((
                d.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        token_usage: 0.80 + (step as f64) * 0.005,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ));
        }
        LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
            all_workers.iter().find(|w| w.url() == url).cloned()
        })
    };

    let p_arr: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let d_arr: Arc<[Arc<dyn Worker>]> = Arc::from(decodes.as_slice());
    let p_list =
        PublishedList::with_summary(Arc::clone(&p_arr), PoolRoutingSummary::from_workers(&p_arr));
    let d_list =
        PublishedList::with_summary(Arc::clone(&d_arr), PoolRoutingSummary::from_workers(&d_arr));
    let all_33: Vec<u32> = (0..33u32).collect();
    let classes = PartnerClasses::number(33, [all_33.as_slice(), all_33.as_slice()]);

    let gen0 = make_surging(0);
    let d_members = engine.members_of(d_list.lent());
    let d_records = d_members.records(engine.standing_spec(), engine.clock());
    let d_index = Arc::clone(d_records.overflow_index().expect("decode overflow index"));
    assert!(d_index.snapshot_for(&d_arr, Some(&gen0)).is_some());

    // Retain 9 subsequent changing surging generations so gen0's held snapshot retires past the
    // 8-generation retention cap.
    let later_gens: Vec<Arc<LoadSnapshot>> = (1..=9).map(make_surging).collect();

    thread_local! {
        static RETIRE_ONCE: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    }
    struct HookReset;
    impl Drop for HookReset {
        fn drop(&mut self) {
            set_before_pd_overflow_hook_for_test(None);
            RETIRE_ONCE.with(|cell| cell.borrow_mut().take());
        }
    }
    let _reset = HookReset;

    let d_index_hook = Arc::clone(&d_index);
    let gens_for_hook = later_gens.clone();
    RETIRE_ONCE.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            for g in &gens_for_hook {
                d_index_hook.sync_loads(g);
            }
        }));
    });
    set_before_pd_overflow_hook_for_test(Some(|| {
        if let Some(f) = RETIRE_ONCE.with(|cell| cell.borrow_mut().take()) {
            f();
        }
    }));

    // Mid-decision retirement: gen0's snapshot is held by `build_pair_overflow`, then retired by
    // 9 surging generations right before `try_pd_overflow`. Placement must retry coherently
    // against gen9, pick p1 (gen9's lowest-KV prefill) via D->P overflow, and never re-ask gates.
    let admission = CountingOpen {
        cap_calls: AtomicUsize::new(0),
        room_calls: AtomicUsize::new(0),
    };
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &admission);
    let mut req = Request::of(
        b"",
        RequestFacts {
            model: "m",
            prompt_tokens: 16,
            ..RequestFacts::default()
        },
    );
    req.constraints.allow_local_overflow = true;
    let dec_mid = lists.decide(&engine, Some(&gen0), Instant::now(), &mut req, None);
    let pick_mid = dec_mid.pick().expect("mid-decision retired retry pick");
    assert_eq!(
        pick_mid.local_side(),
        Some(PairSide::Prefill),
        "mid-decision retirement must retry coherently and keep D->P surge overflow active"
    );
    assert_eq!(
        pick_mid.targets.first().expect("target").position,
        1,
        "retry must evaluate targets coherently against gen9 (p1 lowest KV) rather than gen0 (p0)"
    );
    assert_eq!(admission.cap_calls.load(Ordering::Relaxed), 2);
    assert_eq!(admission.room_calls.load(Ordering::Relaxed), 33);
    assert_eq!(later_gens.len(), 9);
}
