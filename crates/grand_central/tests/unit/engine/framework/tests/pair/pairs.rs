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

#[test]
fn a_pairs_retry_prefers_prefills_with_an_untried_decode_that_keeps_room() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let pick_pair = |prefills: &[Candidate],
                     decodes: &[Candidate],
                     table: PairTable<'_>,
                     tried: &[WorkerId],
                     prefill_cx: Constraints<'_>| {
        let facts = RequestFacts {
            model: "m",
            tried,
            ..RequestFacts::default()
        };
        let pools = PairPools {
            prefills,
            decodes,
            table,
            ..PairPools::default()
        };
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &prefill_cx,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let first = decision
            .pick()
            .expect("a pair pick")
            .targets
            .first()
            .expect("a lead target");
        (first.position, first.pair.expect("decode").decode_position)
    };

    // Case 1: P1 pairs with D1 (tried, free) and D2 (untried, full); P2 pairs with D3 (untried, free).
    // Passthrough picks the first candidate, so without steering P1 is kept and has-room restores D1.
    let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
    let decodes = [
        row(0, 20, 1, true),
        row(1, 21, 1, false),
        row(2, 22, 2, true),
    ];
    assert_eq!(
        pick_pair(
            &prefills,
            &decodes,
            PairTable::default(),
            &[WorkerId(20)],
            Constraints::default(),
        ),
        (1, 2),
        "full D2 must not keep P1 ahead of P2 with free untried D3"
    );

    // Case 2: Lenient pairing P1<->{D1, D2}, P2<->{D1}; D1 tried -> P1/D2.
    let lenient_ends = [2, 3];
    let lenient_classes = [1, 2, 1];
    let lenient_table = PairTable::new(&lenient_ends, &lenient_classes);
    let lenient_decodes = [row(0, 20, 1, true), row(1, 21, 2, true)];
    assert_eq!(
        pick_pair(
            &[row(0, 11, 2, true), row(1, 10, 1, true)],
            &lenient_decodes,
            lenient_table,
            &[WorkerId(20)],
            Constraints::default(),
        ),
        (1, 1),
        "lenient retry must pick P1/D2 over P2/D1"
    );

    // Case 3: All untried decodes full (P1<->D1 tried free, P2<->D2 untried full) -> P2/D2.
    assert_eq!(
        pick_pair(
            &prefills,
            &[row(0, 20, 1, true), row(1, 21, 2, false)],
            PairTable::default(),
            &[WorkerId(20)],
            Constraints::default(),
        ),
        (1, 1),
        "when all untried decodes are full, prefer P2/D2 over tried D1"
    );

    // Case 4: P2 unhealthy -> fall back to open P1/D1.
    let mut p2_down = prefills;
    p2_down[1].health.healthy = false;
    assert_eq!(
        pick_pair(
            &p2_down,
            &[row(0, 20, 1, true), row(1, 21, 2, true)],
            PairTable::default(),
            &[WorkerId(20)],
            Constraints::default(),
        ),
        (0, 0),
        "when the only untried-partner prefill is unhealthy, fall back to P1/D1"
    );

    // Case 5: Only prefill P1 was tried (no decode tried), D1 free, D2 full -> must pick untried P2/D2.
    assert_eq!(
        pick_pair(
            &prefills,
            &[row(0, 20, 1, true), row(1, 21, 2, false)],
            PairTable::default(),
            &[WorkerId(10)],
            Constraints::default(),
        ),
        (1, 1),
        "a prefill-only retry must not narrow back onto tried P1 because D2 lacks room"
    );

    // Case 6: Explicit target_worker on prefill stays on the targeted prefill.
    assert_eq!(
        pick_pair(
            &prefills,
            &[row(0, 20, 1, true), row(1, 21, 2, true)],
            PairTable::default(),
            &[WorkerId(20)],
            Constraints {
                target_worker: Some(0),
                ..Constraints::default()
            },
        ),
        (0, 0),
        "explicit prefill target_worker must not be redirected"
    );
}

#[test]
fn a_pairs_retry_does_not_inherit_stale_overload_lift_from_reused_scratch() {
    use rustc_hash::FxHashMap;

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let mut engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    engine.set_overload_refusal(0, false, false);

    let row = |pos: u32, id: u64, class: u32, room: bool, overloaded: bool| {
        let mut c = Candidate {
            id: WorkerId(id),
            position: pos,
            pair_class: class,
            has_capacity: true,
            has_room: room,
            ..candidate(pos, 0)
        };
        c.health.overloaded = overloaded;
        c
    };

    let mut scratch = Scratch::new();
    let prefills = [row(0, 10, 1, true, false), row(1, 11, 2, true, false)];
    let all_overloaded = [row(0, 20, 1, true, true), row(1, 21, 2, true, true)];
    let seed_decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &all_overloaded,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        seed_decision.pick().expect("lifted pick").trace.lifted,
        LiftedVeto::Overload,
        "first all-overloaded decision must lift overload on shared scratch"
    );

    // Reusing the same scratch after an all-overloaded decision: D1 is healthy (tried) while D2 is
    // overloaded (untried). Retry steering must not inherit the stale overload lift and admit D2.
    let mixed_decodes = [row(0, 20, 1, true, false), row(1, 21, 2, true, true)];
    let decode_places: FxHashMap<WorkerId, u32> =
        [(WorkerId(20), 0), (WorkerId(21), 1)].into_iter().collect();
    let retry_decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(20)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &mixed_decodes,
            decode_places: Some(&decode_places),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let pick = retry_decision.pick().expect("a pair pick");
    let lead = pick.targets.first().expect("a lead target");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (0, 0),
        "reused scratch must not inherit stale overload lift to admit overloaded untried D2"
    );
    assert_eq!(pick.trace.lifted, LiftedVeto::None);

    // Genuine all-overloaded retry still lifts overload and steers toward untried overloaded D2.
    let lifted_retry = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(20)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &all_overloaded,
            decode_places: Some(&decode_places),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let lifted_pick = lifted_retry.pick().expect("lifted retry pick");
    let lifted_lead = lifted_pick.targets.first().expect("lead target");
    assert_eq!(
        (
            lifted_lead.position,
            lifted_lead.pair.expect("decode").decode_position
        ),
        (1, 1),
        "genuine all-overloaded retry must still prefer untried overloaded D2"
    );
    assert_eq!(lifted_pick.trace.lifted, LiftedVeto::Overload);
}

#[test]
fn a_pairs_retry_still_steers_when_tried_decode_fails_hard_filters() {
    use rustc_hash::FxHashMap;

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool, breaker_open: bool| {
        let mut c = Candidate {
            id: WorkerId(id),
            position: pos,
            pair_class: class,
            has_capacity: true,
            has_room: room,
            ..candidate(pos, 0)
        };
        c.health.breaker_open = breaker_open;
        c
    };

    let prefills = [row(0, 10, 1, true, false), row(1, 11, 2, true, false)];
    // D1 is tried and its breaker opened (fails Healthy), D2 is healthy but full, D3 is healthy and free.
    let decodes = [
        row(0, 20, 1, true, true),
        row(1, 21, 1, false, false),
        row(2, 22, 2, true, false),
    ];
    let decode_places: FxHashMap<WorkerId, u32> =
        [(WorkerId(20), 0), (WorkerId(21), 1), (WorkerId(22), 2)]
            .into_iter()
            .collect();
    for places in [Some(&decode_places), None] {
        let decision = engine.decide_pair(
            &RequestFacts {
                model: "m",
                tried: &[WorkerId(20)],
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                decode_places: places,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let lead = decision
            .pick()
            .expect("pair pick")
            .targets
            .first()
            .expect("lead target");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (1, 2),
            "open breaker on tried D1 must keep retry steering active so P2/D3 beats P1/full-D2"
        );
    }

    // An untried decoder failing hard filters (D4) must not enter preference tiers to promote P1.
    let with_dead_untried = [
        row(0, 20, 1, true, true),
        row(1, 21, 1, false, false),
        row(2, 23, 1, true, true),
        row(3, 22, 2, true, false),
    ];
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(20)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &with_dead_untried,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead = decision
        .pick()
        .expect("pair pick")
        .targets
        .first()
        .expect("lead target");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (1, 3),
        "untried decoder failing Healthy must not enter preference tiers"
    );
}

#[test]
fn a_pairs_retry_preserves_ordered_soft_filter_fallback_in_tiers() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::{
            cost_terms::{CostTerm, LoadField},
            filters::{HasCapacity, HasRoom, HasRoomRule, Healthy, NotOverloaded, NotTried},
        },
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let running_rule = HasRoomRule::new(
        &[(CostTerm::Load(LoadField::Running), 1.0)],
        0.0,
        0.0,
        2.0,
        0.0,
        None,
    );
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(running_rule),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        load: None,
        ..candidate(pos, 0)
    };

    let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
    let decodes = [
        row(0, 20, 1, true),
        row(1, 21, 1, false),
        row(2, 22, 2, true),
    ];
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(20)],
            ..RequestFacts::default()
        },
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
    let lead = decision
        .pick()
        .expect("pair pick")
        .targets
        .first()
        .expect("lead target");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (1, 2),
        "an emptying trailing soft filter must restore earlier HasRoom preference so P2/D3 beats P1/D1"
    );
}

#[test]
fn a_pairs_retry_computes_tiers_against_active_first_partners() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let run = |prefills: &[Candidate],
               decodes: &[Candidate],
               table: PairTable<'_>,
               first: FirstPartners<'_>,
               tried: &[WorkerId]| {
        engine.decide_pair(
            &RequestFacts {
                model: "m",
                tried,
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            PairPools {
                prefills,
                decodes,
                table,
                first,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };

    // Case 1: P1 first={1(D1 tried), 2(D2 full)}, fallback={3(D_fb free)}; P2 first={4(D3 free)}.
    // Unusable fallback D_fb must not promote P1 over P2/D3 while first partners are active.
    let t1_ends = [3, 4];
    let t1_classes = [1, 2, 3, 4];
    let f1_ends = [2, 3];
    let f1_classes = [1, 2, 4];
    let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
    let decodes = [
        row(0, 20, 1, true),
        row(1, 21, 2, false),
        row(2, 22, 3, true),
        row(3, 23, 4, true),
    ];
    let d1 = run(
        &prefills,
        &decodes,
        PairTable::new(&t1_ends, &t1_classes),
        FirstPartners::new(&f1_ends, &f1_classes),
        &[WorkerId(20)],
    );
    let l1 = d1.pick().expect("pair").targets.first().expect("lead");
    assert_eq!(
        (l1.position, l1.pair.expect("decode").decode_position),
        (1, 3),
        "fallback D_fb must not promote P1 into tier 1 over P2's free first partner D3"
    );

    // Case 2: P1 table={1,2} first={1}; P2 table={2} first={2}; D1 tried, D2 untried -> P2/D2.
    let t2_ends = [2, 3];
    let t2_classes = [1, 2, 2];
    let f2_ends = [1, 2];
    let f2_classes = [1, 2];
    let d2 = run(
        &prefills,
        &[row(0, 20, 1, true), row(1, 21, 2, true)],
        PairTable::new(&t2_ends, &t2_classes),
        FirstPartners::new(&f2_ends, &f2_classes),
        &[WorkerId(20)],
    );
    let l2 = d2.pick().expect("pair").targets.first().expect("lead");
    assert_eq!(
        (l2.position, l2.pair.expect("decode").decode_position),
        (1, 1),
        "non-first untried partner must not keep P1 ahead of P2's untried first partner D2"
    );

    // Case 3: First-partner prefill P3 is unhealthy, so prefill falls back to full PairTable;
    // fallback tiers must then steer P2/free-D3 over P1/full-D2 (avoiding tried D1).
    let t3_ends = [2, 3, 4];
    let t3_classes = [1, 2, 3, 4];
    let f3_ends = [0, 0, 1];
    let f3_classes = [4];
    let mut p3_down = [
        row(0, 10, 1, true),
        row(1, 11, 2, true),
        row(2, 12, 3, true),
    ];
    p3_down[2].health.healthy = false;
    let d3 = run(
        &p3_down,
        &[
            row(0, 20, 1, true),
            row(1, 21, 2, false),
            row(2, 22, 3, true),
            row(3, 23, 4, true),
        ],
        PairTable::new(&t3_ends, &t3_classes),
        FirstPartners::new(&f3_ends, &f3_classes),
        &[WorkerId(20)],
    );
    let l3 = d3.pick().expect("pair").targets.first().expect("lead");
    assert_eq!(
        (l3.position, l3.pair.expect("decode").decode_position),
        (1, 2),
        "when first-partner prefill sheds, fallback to full PairTable must still pick P2/free-D3"
    );

    // Case 4: No hard-open decodes with FirstPartners present must shed cleanly without reading
    // row positions left in decode buffers as pair classes.
    let mut down_decodes = [row(0, 20, 1, true), row(1, 21, 2, true)];
    down_decodes[0].health.healthy = false;
    down_decodes[1].health.healthy = false;
    let d4 = run(
        &prefills,
        &down_decodes,
        PairTable::new(&t2_ends, &t2_classes),
        FirstPartners::new(&f2_ends, &f2_classes),
        &[WorkerId(20)],
    );
    assert_eq!(
        shed_of(&d4),
        Some((ShedReason::NoEndpoints, "healthy")),
        "empty open decode classes must shed without spurious first-partner marks"
    );
}

#[test]
fn a_pairs_retry_shadow_prefill_agrees_on_plain_and_placed_paths() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let make_prefill = |name: &str| Profile {
        name: name.into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let make_decode = || Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let lends: &dyn Fn(u16) -> Option<(&'static dyn LentRing, &'static [u64])> = &|_| None;

    for (label, sessions, session_key) in [
        ("plain", None, Identity::default()),
        (
            "placed",
            Some(SessionRule {
                assignment: Assignment::Delegate,
                inflight_cap: 0,
                sides: SessionSides::Prefill,
                ..SESSIONS
            }),
            Identity::hashed(7),
        ),
    ] {
        let engine = Engine::new(
            vec![
                make_prefill("live-prefill"),
                make_prefill("shadow-prefill"),
                make_decode(),
            ],
            vec![Binding {
                decode_profile: Some(2),
                shadow: Some(1),
                sessions,
                ..pair_binding()
            }],
            1,
            Needs::default(),
        );
        let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
        let decodes = [row(0, 20, 1, true), row(1, 21, 2, true)];
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let retry_facts = RequestFacts {
            model: "m",
            tried: &[WorkerId(20)],
            session_key,
            ..RequestFacts::default()
        };
        let (pool, cx) = (PoolFacts::default(), Constraints::default());
        let mut scratch = Scratch::new();
        let live = engine.decide_pair(&retry_facts, &pool, pools, &cx, &cx, &mut scratch);
        let live_pick = live.pick().expect("live pair pick");
        let live_pos = live_pick.targets.first().expect("live lead").position;
        assert_eq!(live_pos, 1, "{label}: live retry must pick P2");

        let shadow = engine
            .shadow_side(
                0,
                PairSide::Prefill,
                &retry_facts,
                &pool,
                pools,
                &cx,
                &cx,
                live_pick,
                &mut scratch,
                lends,
            )
            .expect("prefill shadow decision");
        let shadow_pos = shadow
            .pick()
            .expect("shadow pick")
            .targets
            .first()
            .expect("shadow lead")
            .position;
        assert_eq!(
            shadow_pos, live_pos,
            "{label}: identical shadow prefill must agree with live P2 on decode retry"
        );

        // Reusing scratch on a fresh non-retry request must clear retained retry tiers.
        let fresh_facts = RequestFacts {
            model: "m",
            ..RequestFacts::default()
        };
        let fresh_live = engine.decide_pair(&fresh_facts, &pool, pools, &cx, &cx, &mut scratch);
        let fresh_pick = fresh_live.pick().expect("fresh live pick");
        let fresh_shadow = engine
            .shadow_side(
                0,
                PairSide::Prefill,
                &fresh_facts,
                &pool,
                pools,
                &cx,
                &cx,
                fresh_pick,
                &mut scratch,
                lends,
            )
            .expect("fresh shadow decision");
        assert_eq!(
            fresh_shadow
                .pick()
                .expect("fresh shadow pick")
                .targets
                .first()
                .expect("lead")
                .position,
            0,
            "{label}: fresh non-retry shadow must not inherit stale retry tiers from reused scratch"
        );
    }

    // FirstPartners shadow prefill must also agree on the active first-partner tiers.
    let engine = Engine::new(
        vec![
            make_prefill("live-prefill"),
            make_prefill("shadow-prefill"),
            make_decode(),
        ],
        vec![Binding {
            decode_profile: Some(2),
            shadow: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
    let decodes = [
        row(0, 20, 1, true),
        row(1, 21, 2, false),
        row(2, 22, 3, true),
        row(3, 23, 4, true),
    ];
    let t_ends = [3, 4];
    let t_classes = [1, 2, 3, 4];
    let f_ends = [2, 3];
    let f_classes = [1, 2, 4];
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: PairTable::new(&t_ends, &t_classes),
        first: FirstPartners::new(&f_ends, &f_classes),
        ..PairPools::default()
    };
    let facts = RequestFacts {
        model: "m",
        tried: &[WorkerId(20)],
        ..RequestFacts::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let live = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let live_pick = live.pick().expect("live pair pick");
    let shadow = engine
        .shadow_side(
            0,
            PairSide::Prefill,
            &facts,
            &pool,
            pools,
            &cx,
            &cx,
            live_pick,
            &mut scratch,
            lends,
        )
        .expect("first-partner shadow decision");
    assert_eq!(
        shadow
            .pick()
            .expect("shadow pick")
            .targets
            .first()
            .expect("lead")
            .position,
        1,
        "FirstPartners shadow prefill must agree with live P2"
    );
}

#[test]
fn a_pairs_retry_narrows_prefill_tiers_in_a_single_pass() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let make_engine = |hosted_prefill: bool| {
        let healthy: Box<dyn Filter> = if hosted_prefill {
            Box::new(Hosted(Box::new(Healthy)))
        } else {
            Box::new(Healthy)
        };
        let prefill_profile = Profile {
            name: "prefill".into(),
            filters: vec![
                healthy,
                Box::new(NotOverloaded),
                Box::new(HasCapacity),
                Box::new(NotTried),
            ],
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        };
        let decode_profile = Profile {
            name: "decode".into(),
            filters: vec![
                Box::new(Healthy),
                Box::new(NotOverloaded),
                Box::new(HasRoom),
                Box::new(NotTried),
            ],
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        };
        let engine = Engine::new(
            vec![prefill_profile, decode_profile],
            vec![Binding {
                decode_profile: Some(1),
                ..pair_binding()
            }],
            1,
            Needs::default(),
        );
        assert_eq!(engine.row_tests[0].is_none(), hosted_prefill);
        engine
    };
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };

    for hosted in [false, true] {
        let label = if hosted { "staged" } else { "folded" };
        let engine = make_engine(hosted);
        let mut scratch = Scratch::new();

        // Only the last of 32 surviving prefills matches tier 0: pair_class is read once per row.
        let prefills: Vec<Candidate> = (0..32u32)
            .map(|i| row(i, 100 + u64::from(i), if i == 31 { 2 } else { 1 }, true))
            .collect();
        let decodes = [
            row(0, 200, 1, true),
            row(1, 201, 1, false),
            row(2, 202, 2, true),
        ];
        let facts = RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        };
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        };
        let _ = take_prefill_tier_reads();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (31, 2),
            "{label}: last prefill in tier 0 must win"
        );
        assert_eq!(
            reads,
            prefills.len(),
            "{label}: single-pass tier narrowing must read each prefill pair_class once"
        );

        // Tier-0 empty, only the last prefill matches tier 1 (untried full decode): still one pass.
        let decodes_t1 = [row(0, 200, 1, true), row(1, 202, 2, false)];
        let _ = take_prefill_tier_reads();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes_t1,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (31, 1),
            "{label}: last prefill in tier 1 must win when tier 0 is empty"
        );
        assert_eq!(reads, prefills.len(), "{label}: tier-1 narrowing one pass");

        // Mid-stream promotion tier 2 -> tier 1 -> tier 0 keeps ascending order of tier-0 rows.
        let mixed: Vec<Candidate> = [1, 2, 2, 3, 1, 3]
            .into_iter()
            .enumerate()
            .map(|(i, c)| row(i as u32, 300 + i as u64, c, true))
            .collect();
        let mixed_decodes = [
            row(0, 200, 1, true),
            row(1, 201, 2, false),
            row(2, 202, 3, true),
        ];
        let _ = take_prefill_tier_reads();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &mixed,
                decodes: &mixed_decodes,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (3, 2),
            "{label}: first tier-0 survivor after tier-1 rows must win"
        );
        assert_eq!(reads, mixed.len(), "{label}: mixed promotion one pass");

        // When no surviving prefill matches tier 0 or tier 1, fall back to surviving tier-2 rows.
        let mut t0_down = prefills.clone();
        t0_down[31].health.healthy = false;
        let _ = take_prefill_tier_reads();
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills: &t0_down,
                decodes: &decodes_t1,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (0, 0),
            "{label}: unhealthy preferred prefill must fall back to open tier-2 prefill"
        );
        assert!(
            reads <= t0_down.len(),
            "{label}: fallback reads at most once per prefill ({reads} > {})",
            t0_down.len()
        );

        // Soft-filter fallback on the final prefill stage (every prefill is tried): NotTried
        // empties and restores best-tier survivors without a second pair_class read.
        let mut all_tried: Vec<WorkerId> = prefills.iter().map(|p| p.id).collect();
        all_tried.push(WorkerId(200));
        let _ = take_prefill_tier_reads();
        let decision = engine.decide_pair(
            &RequestFacts {
                model: "m",
                tried: &all_tried,
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (31, 2),
            "{label}: soft-filter fallback must still prefer tier-0 prefill"
        );
        let expected_reads = if hosted {
            prefills.len()
        } else {
            prefills.len() + FOLD_LEAD
        };
        assert_eq!(
            reads, expected_reads,
            "{label}: soft-filter fallback must read each prefill pair_class once (plus FOLD_LEAD on folded bail-out)"
        );
    }

    // Hard-only staged prefill (no soft filters) and reordered staged prefill (soft before hard).
    let prefills: Vec<Candidate> = (0..16u32)
        .map(|i| row(i, 100 + u64::from(i), if i == 15 { 2 } else { 1 }, true))
        .collect();
    let decodes = [
        row(0, 200, 1, true),
        row(1, 201, 1, false),
        row(2, 202, 2, true),
    ];
    let facts = RequestFacts {
        model: "m",
        tried: &[WorkerId(200)],
        ..RequestFacts::default()
    };
    let make_decode = || Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    for (name, filters) in [
        (
            "hard-only",
            vec![
                Box::new(Hosted(Box::new(Healthy))) as Box<dyn Filter>,
                Box::new(NotOverloaded),
                Box::new(HasCapacity),
            ],
        ),
        (
            "reordered",
            vec![
                Box::new(NotTried) as Box<dyn Filter>,
                Box::new(Hosted(Box::new(Healthy))),
                Box::new(HasCapacity),
            ],
        ),
    ] {
        let engine = Engine::new(
            vec![
                Profile {
                    name: "prefill".into(),
                    filters,
                    scorers: Vec::new(),
                    picker: Box::new(Passthrough),
                },
                make_decode(),
            ],
            vec![Binding {
                decode_profile: Some(1),
                ..pair_binding()
            }],
            1,
            Needs::default(),
        );
        let _ = take_prefill_tier_reads();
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
        let reads = take_prefill_tier_reads();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (15, 2),
            "{name}: staged prefill must compact to tier 0 in its final retain"
        );
        assert_eq!(
            reads,
            prefills.len(),
            "{name}: staged prefill must read each prefill pair_class once"
        );
    }

    // Staged prefill must not build a worker-sized tier table before health filtering: when 31 of
    // 32 prefills are unhealthy, only the single healthy survivor reads pair_class for tiering.
    let staged_engine = make_engine(true);
    let mut mostly_unhealthy: Vec<Candidate> = (0..32u32)
        .map(|i| row(i, 500 + u64::from(i), if i == 31 { 2 } else { 1 }, true))
        .collect();
    for p in &mut mostly_unhealthy[..31] {
        p.health.healthy = false;
    }
    let _ = take_prefill_tier_reads();
    let decision = staged_engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills: &mostly_unhealthy,
            decodes: &decodes,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let reads = take_prefill_tier_reads();
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (31, 2)
    );
    assert_eq!(
        reads, 1,
        "staged prefill must evaluate class tiers only on post-health survivors, not all workers"
    );
}

#[test]
fn a_pairs_retry_preserves_decode_early_exit_when_all_classes_open() {
    use rustc_hash::FxHashMap;

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let ends = [1, 2];
    let classes = [1, 2];
    let table = PairTable::new(&ends, &classes);
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let prefills = [row(0, 10, 1, true), row(1, 11, 2, true)];
    let mut scratch = Scratch::new();

    // Case A: 64 decodes across 2 classes; D0 tried (c1), D1 untried free (c1), D2 untried free (c2).
    // Must exit after 3 rows without draining D3..D63, with or without decode_places.
    let decodes_front: Vec<Candidate> = (0..64u32)
        .map(|i| {
            row(
                i,
                200 + u64::from(i),
                if i < 2 || i % 2 == 1 { 1 } else { 2 },
                true,
            )
        })
        .collect();
    let places_front: FxHashMap<WorkerId, u32> =
        decodes_front.iter().map(|d| (d.id, d.position)).collect();
    for decode_places in [None, Some(&places_front)] {
        let _ = pair::take_decode_partner_rows();
        let decision = engine.decide_pair(
            &RequestFacts {
                model: "m",
                tried: &[WorkerId(200)],
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes_front,
                table,
                decode_places,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let visited = pair::take_decode_partner_rows();
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (0, 1),
            "class 1 has untried free D1 so P0 pairs with D1"
        );
        assert_eq!(
            visited, 3,
            "decode partner pass must exit once all classes are open in tier 0 (visited {visited})"
        );
    }

    // Case B: Tried decode is the very last row (D63), while D0 (c1) and D1 (c2) open both classes
    // immediately -> with decode_places, exits after 2 rows.
    let decodes_tail: Vec<Candidate> = (0..64u32)
        .map(|i| {
            row(
                i,
                300 + u64::from(i),
                if i % 2 == 0 || i == 63 { 1 } else { 2 },
                true,
            )
        })
        .collect();
    let places_tail: FxHashMap<WorkerId, u32> =
        decodes_tail.iter().map(|d| (d.id, d.position)).collect();
    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(363)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_tail,
            table,
            decode_places: Some(&places_tail),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        pair::take_decode_partner_rows(),
        2,
        "indexed decode_places must exit as soon as both classes open in tier 0"
    );
    assert!(decision.pick().is_some());

    // Case C: Overload-lifted retry also preserves early exit on the lifted pass (64 + 3 = 67).
    let mut overloaded = decodes_front.clone();
    for d in &mut overloaded {
        d.health.overloaded = true;
    }
    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &overloaded,
            table,
            decode_places: Some(&places_front),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        pair::take_decode_partner_rows(),
        67,
        "overload-lifted retry must exit early on the lifted pass too"
    );
    assert!(decision.pick().is_some());

    // Case D: Class 1 only opens with room on the very last decode (D63): must keep scanning and
    // discover D63 instead of exiting early after D1 opens class 2.
    let decodes_late: Vec<Candidate> = (0..64u32)
        .map(|i| match i {
            0 => row(i, 400, 1, true),
            1 => row(i, 401, 2, true),
            63 => row(i, 463, 1, true),
            _ => row(i, 400 + u64::from(i), 1, false),
        })
        .collect();
    let places_late: FxHashMap<WorkerId, u32> =
        decodes_late.iter().map(|d| (d.id, d.position)).collect();
    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(400)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_late,
            table,
            decode_places: Some(&places_late),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(pair::take_decode_partner_rows(), 64);
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (0, 63),
        "must not exit early before class 1 finds its late free untried decode D63"
    );

    // Case E: First attempt (empty tried/excluded) bypasses steered scan completely.
    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_front,
            table,
            decode_places: Some(&places_front),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        pair::take_decode_partner_rows(),
        0,
        "first-attempt pair decision must stay on the unsteered decode pass"
    );
    assert!(decision.pick().is_some());
}

#[test]
fn a_pairs_retry_evaluates_staged_soft_filters_in_a_single_decode_pass() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    #[derive(Debug)]
    struct CountingSoft {
        row_wise: bool,
        bit: u32,
        watched_class: u32,
        watched_calls: Arc<AtomicUsize>,
    }

    impl Filter for CountingSoft {
        fn name(&self) -> &'static str {
            "counting-soft"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            self.row_wise
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            if c.pair_class == self.watched_class {
                self.watched_calls.fetch_add(1, Ordering::Relaxed);
            }
            (c.in_flight & self.bit) != 0
        }
    }

    let row = |pos: u32, id: u64, class: u32, room: bool, flags: u32| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        in_flight: flags,
        ..candidate(pos, 0)
    };
    let make_prefill = || Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };

    // Topology with FirstPartners:
    // P1: table {1, 2, 3}, first {1 (D0 tried), 2 (full)} + fallback 3 (free, passes s1)
    // P2: table {4}, first {4 (free, fails s1)}
    let t_ends = [3, 4];
    let t_classes = [1, 2, 3, 4];
    let f_ends = [2, 3];
    let f_classes = [1, 2, 4];
    let prefills = [row(0, 10, 1, true, 0), row(1, 11, 2, true, 0)];
    let mut decodes = vec![
        row(0, 200, 1, true, 1),
        row(1, 201, 2, false, 0),
        row(2, 202, 2, false, 0),
    ];
    for i in 0..10u32 {
        decodes.push(row(3 + i, 300 + u64::from(i), 3, true, 1));
    }
    decodes.push(row(13, 400, 4, true, 0));

    // Cases A & B: both row-wise and non-row-wise staged soft filters must inspect non-chosen
    // class-3 fallback decodes at most once (zero rescans via fill_retry_tiers / run_soft_tiers)
    // while still picking P2/D(13) over P1's unusable fallback.
    for row_wise in [true, false] {
        let watched_calls = Arc::new(AtomicUsize::new(0));
        let decode_profile = Profile {
            name: "decode".into(),
            filters: vec![
                Box::new(Healthy),
                Box::new(NotOverloaded),
                Box::new(HasRoom),
                Box::new(CountingSoft {
                    row_wise,
                    bit: 1,
                    watched_class: 3,
                    watched_calls: Arc::clone(&watched_calls),
                }),
                Box::new(NotTried),
            ],
            scorers: Vec::new(),
            picker: Box::new(Passthrough),
        };
        let engine = Engine::new(
            vec![make_prefill(), decode_profile],
            vec![Binding {
                decode_profile: Some(1),
                ..pair_binding()
            }],
            1,
            Needs::default(),
        );
        let decision = engine.decide_pair(
            &RequestFacts {
                model: "m",
                tried: &[WorkerId(200)],
                ..RequestFacts::default()
            },
            &PoolFacts::default(),
            PairPools {
                prefills: &prefills,
                decodes: &decodes,
                table: PairTable::new(&t_ends, &t_classes),
                first: FirstPartners::new(&f_ends, &f_classes),
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let lead = decision
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead");
        assert_eq!(
            (lead.position, lead.pair.expect("decode").decode_position),
            (1, 13),
            "row_wise={row_wise}: fallback class 3 must not promote P1 over P2's free first partner"
        );
        let calls = watched_calls.load(Ordering::Relaxed);
        assert!(
            calls <= 10,
            "row_wise={row_wise}: staged soft filter rescanned 10 class-3 decodes ({calls} calls > 10)"
        );
        if row_wise {
            assert_eq!(
                calls, 1,
                "row_wise=true: class 3 already hit all soft filters on its first decode"
            );
        }
    }

    // Case C: First-partner non-chosen class under non-row-wise staged filter must not be rescanned
    // by a second run_soft_tiers pass for FirstPartners.
    let fp_calls = Arc::new(AtomicUsize::new(0));
    let decode_fp = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(CountingSoft {
                row_wise: false,
                bit: 1,
                watched_class: 2,
                watched_calls: Arc::clone(&fp_calls),
            }),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine_fp = Engine::new(
        vec![make_prefill(), decode_fp],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decodes_fp = [
        row(0, 200, 1, true, 1),
        row(1, 201, 2, true, 0),
        row(2, 202, 2, true, 0),
        row(3, 400, 4, true, 1),
    ];
    let decision_fp = engine_fp.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_fp,
            table: PairTable::new(&t_ends, &t_classes),
            first: FirstPartners::new(&f_ends, &f_classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_fp = decision_fp
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_fp.position,
            lead_fp.pair.expect("decode").decode_position
        ),
        (1, 3),
        "first-partner staged retry must pick P2 whose decode passes both HasRoom and s1"
    );
    assert_eq!(
        fp_calls.load(Ordering::Relaxed),
        2,
        "non-chosen first-partner class-2 decodes must be evaluated once each, never rescanned"
    );

    // Case D: 3-stage ordered fallback under FirstPartners where fallback passes all 3 stages
    // (0b111), while among first partners s1 empties (both 0) and s2 breaks the tie (0b101 > 0b100).
    let noop = Arc::new(AtomicUsize::new(0));
    let decode_three = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(CountingSoft {
                row_wise: true,
                bit: 1,
                watched_class: 99,
                watched_calls: Arc::clone(&noop),
            }),
            Box::new(CountingSoft {
                row_wise: true,
                bit: 2,
                watched_class: 99,
                watched_calls: Arc::clone(&noop),
            }),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine_three = Engine::new(
        vec![make_prefill(), decode_three],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decodes_three = [
        row(0, 200, 1, true, 3),
        row(1, 201, 2, true, 0),
        row(2, 202, 3, true, 3),
        row(3, 203, 4, true, 2),
    ];
    let decision_three = engine_three.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_three,
            table: PairTable::new(&t_ends, &t_classes),
            first: FirstPartners::new(&f_ends, &f_classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_three = decision_three
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_three.position,
            lead_three.pair.expect("decode").decode_position
        ),
        (1, 3),
        "first-partner 3-stage fallback must pick 0b101 (P2/D3) over 0b100 (P1/D1) despite 0b111 fallback"
    );

    // Case E: >64 soft filters (SoftMode::Words) still resolves lexicographic-max in one pass.
    let word_calls = Arc::new(AtomicUsize::new(0));
    let mut many_filters: Vec<Box<dyn Filter>> = vec![
        Box::new(Healthy),
        Box::new(NotOverloaded),
        Box::new(HasRoom),
    ];
    for _ in 0..64 {
        many_filters.push(Box::new(CountingSoft {
            row_wise: true,
            bit: 1,
            watched_class: 99,
            watched_calls: Arc::clone(&noop),
        }));
    }
    many_filters.push(Box::new(CountingSoft {
        row_wise: true,
        bit: 2,
        watched_class: 1,
        watched_calls: Arc::clone(&word_calls),
    }));
    many_filters.push(Box::new(NotTried));
    let engine_many = Engine::new(
        vec![
            make_prefill(),
            Profile {
                name: "decode".into(),
                filters: many_filters,
                scorers: Vec::new(),
                picker: Box::new(Passthrough),
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let ends_many = [1, 2];
    let classes_many = [1, 2];
    let decodes_many = [
        row(0, 200, 1, true, 3),
        row(1, 201, 1, true, 1),
        row(2, 202, 2, true, 3),
    ];
    let decision_many = engine_many.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_many,
            table: PairTable::new(&ends_many, &classes_many),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_many = decision_many
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_many.position,
            lead_many.pair.expect("decode").decode_position
        ),
        (1, 2),
        "66-stage soft filter must prefer class 2 passing stage 66 in a single decode pass"
    );
    assert_eq!(
        word_calls.load(Ordering::Relaxed),
        1,
        "non-chosen class-1 untried decode must be evaluated once under >64 soft filters"
    );
}

#[test]
fn a_pairs_retry_preserves_ordered_survivors_for_non_row_wise_soft_filters() {
    use std::sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        Arc,
    };

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    // Stateful non-row-wise soft filter that latches the first pair_class it sees.
    #[derive(Debug)]
    struct FirstSeenClass {
        latched: Arc<AtomicU32>,
        retain_calls: Arc<AtomicUsize>,
    }

    impl Filter for FirstSeenClass {
        fn name(&self) -> &'static str {
            "first-seen-class"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            false
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            let _ = self.latched.compare_exchange(
                0,
                c.pair_class,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            c.pair_class == self.latched.load(Ordering::Relaxed)
        }

        fn retain(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            cx: &Constraints<'_>,
            kept: &mut Vec<u32>,
        ) {
            self.retain_calls.fetch_add(1, Ordering::Relaxed);
            kept.retain(|&i| self.keep(facts, &candidates[i as usize], cx));
        }
    }

    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let make_prefill = || Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let prefills = [
        row(0, 10, 3, true),
        row(1, 11, 1, true),
        row(2, 12, 2, true),
    ];
    let ends = [1, 2, 3];
    let classes = [1, 2, 3];

    // Case A: HasRoom followed by stateful non-row-wise FirstSeenClass.
    // Untried rows: [full class 1, free class 2, free class 1]. Ordered stages eliminate full
    // class 1 before FirstSeenClass runs, so FirstSeenClass sees free class 2 first and picks P2.
    let latched = Arc::new(AtomicU32::new(0));
    let retain_calls = Arc::new(AtomicUsize::new(0));
    let engine = Engine::new(
        vec![
            make_prefill(),
            Profile {
                name: "decode".into(),
                filters: vec![
                    Box::new(Healthy),
                    Box::new(NotOverloaded),
                    Box::new(HasRoom),
                    Box::new(FirstSeenClass {
                        latched: Arc::clone(&latched),
                        retain_calls: Arc::clone(&retain_calls),
                    }),
                    Box::new(NotTried),
                ],
                scorers: Vec::new(),
                picker: Box::new(Passthrough),
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decodes = [
        row(0, 200, 3, true),
        row(1, 201, 1, false),
        row(2, 202, 2, true),
        row(3, 203, 1, true),
    ];
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (2, 2),
        "ordered non-row-wise soft filter must not see full class 1 eliminated by HasRoom"
    );
    assert_eq!(latched.load(Ordering::Relaxed), 2);
    assert!(retain_calls.load(Ordering::Relaxed) >= 2);

    // Case B: When HasRoom empties (all untried rows full), ordered fallback restores all untried
    // rows before FirstSeenClass runs, so FirstSeenClass latches class 1.
    let latched_full = Arc::new(AtomicU32::new(0));
    let retain_full = Arc::new(AtomicUsize::new(0));
    let engine_full = Engine::new(
        vec![
            make_prefill(),
            Profile {
                name: "decode".into(),
                filters: vec![
                    Box::new(Healthy),
                    Box::new(NotOverloaded),
                    Box::new(HasRoom),
                    Box::new(FirstSeenClass {
                        latched: Arc::clone(&latched_full),
                        retain_calls: Arc::clone(&retain_full),
                    }),
                    Box::new(NotTried),
                ],
                scorers: Vec::new(),
                picker: Box::new(Passthrough),
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decodes_full = [
        row(0, 200, 3, true),
        row(1, 201, 1, false),
        row(2, 202, 2, false),
    ];
    let decision_full = engine_full.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_full,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_full = decision_full
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_full.position,
            lead_full.pair.expect("decode").decode_position
        ),
        (1, 1),
        "when HasRoom empties, restored untried rows feed FirstSeenClass in order"
    );
    assert_eq!(latched_full.load(Ordering::Relaxed), 1);

    // Case C: Single non-row-wise soft filter must also run through `retain`, not `SoftMode::One`.
    let latched_one = Arc::new(AtomicU32::new(0));
    let retain_one = Arc::new(AtomicUsize::new(0));
    let engine_one = Engine::new(
        vec![
            make_prefill(),
            Profile {
                name: "decode".into(),
                filters: vec![
                    Box::new(Healthy),
                    Box::new(NotOverloaded),
                    Box::new(FirstSeenClass {
                        latched: Arc::clone(&latched_one),
                        retain_calls: Arc::clone(&retain_one),
                    }),
                    Box::new(NotTried),
                ],
                scorers: Vec::new(),
                picker: Box::new(Passthrough),
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let decision_one = engine_one.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_full,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert_eq!(
        decision_one
            .pick()
            .expect("pair")
            .targets
            .first()
            .expect("lead")
            .position,
        1
    );
    assert!(
        retain_one.load(Ordering::Relaxed) >= 2,
        "single non-row-wise soft filter must evaluate via retain during retry steering"
    );
}

#[test]
fn a_pairs_retry_reuses_precomputed_first_partner_bits_from_partner_classes() {
    use crate::{
        engine::framework::pair_classes::PartnerClasses,
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let make_prefill = || Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![make_prefill(), decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    // P0: table {D0 (tried), D1 (full), D2 (free fallback)}, first {D0, D1}.
    // P1: table {D3 (free)}, first {D3}.
    let pc = PartnerClasses::number_first(4, [(&[0, 1, 2][..], &[0, 1][..]), (&[3][..], &[3][..])]);
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let prefills: Vec<Candidate> = pc
        .prefills()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 10 + i as u64, c, true))
        .collect();
    let rooms = [true, false, true, true];
    let decodes: Vec<Candidate> = pc
        .decodes()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 200 + i as u64, c, rooms[i]))
        .collect();

    let _ = pair_pools::take_first_listed_builds();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: pc.table(),
            first: pc.first(),
            classes: Some(&pc),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let builds = pair_pools::take_first_listed_builds();
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (1, 3),
        "stock HasRoom retry must prefer P1's free first partner over P0's fallback"
    );
    assert_eq!(
        builds, 0,
        "retry with PartnerClasses must reuse precomputed first-partner bits without rebuilding"
    );
}

#[test]
fn a_pairs_retry_avoids_quadratic_bitset_resets_across_improving_masks() {
    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, Healthy, NotOverloaded, NotTried},
    };

    #[derive(Debug)]
    struct RankBit(u32);

    impl Filter for RankBit {
        fn name(&self) -> &'static str {
            "rank-bit"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            (c.in_flight & (1u32 << self.0)) != 0
        }
    }

    const N: u32 = 1024;
    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let mut decode_filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy), Box::new(NotOverloaded)];
    for bit in (0..10u32).rev() {
        decode_filters.push(Box::new(RankBit(bit)));
    }
    decode_filters.push(Box::new(NotTried));
    let decode_profile = Profile {
        name: "decode".into(),
        filters: decode_filters,
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );

    let ends: Vec<u32> = (1..=N).collect();
    let classes: Vec<u32> = (1..=N).collect();
    let prefills: Vec<Candidate> = (0..N)
        .map(|i| Candidate {
            id: WorkerId(10_000 + u64::from(i)),
            position: i,
            pair_class: i + 1,
            has_capacity: true,
            ..candidate(i, 0)
        })
        .collect();
    let mut decodes = Vec::with_capacity(N as usize + 1);
    decodes.push(Candidate {
        id: WorkerId(99_999),
        position: 0,
        pair_class: 1,
        has_room: true,
        in_flight: 0,
        ..candidate(0, 0)
    });
    for i in 0..N {
        decodes.push(Candidate {
            id: WorkerId(20_000 + u64::from(i)),
            position: i + 1,
            pair_class: i + 1,
            has_room: true,
            in_flight: i,
            ..candidate(i + 1, 0)
        });
    }

    let mut scratch = Scratch::new();
    let _ = take_retry_bitset_writes();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(99_999)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let writes = take_retry_bitset_writes();
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (N - 1, N),
        "strictly ascending 10-bit rank must select the top-ranked class"
    );
    assert!(
        writes <= 2 * N as usize,
        "1024 improving promotions must clear only touched words in O(N), not O(N^2/64) (got {writes} word writes)"
    );
}

#[test]
fn a_pairs_retry_exits_early_when_tried_class_is_exhausted() {
    use rustc_hash::FxHashMap;

    use crate::{
        engine::framework::pair_classes::PartnerClasses,
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let mut scratch = Scratch::new();

    // Case A: [1 (D0 tried, healthy), 2 (D1..D63 healthy, free)] -> exits after <= 2 rows.
    let rest: Vec<u32> = (1..64).collect();
    let pc = PartnerClasses::number(64, [&[0u32][..], rest.as_slice()]);
    let prefills: Vec<Candidate> = pc
        .prefills()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 10 + i as u64, c, true))
        .collect();
    let decodes: Vec<Candidate> = pc
        .decodes()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 200 + i as u64, c, true))
        .collect();
    let places: FxHashMap<WorkerId, u32> = decodes.iter().map(|d| (d.id, d.position)).collect();

    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: pc.table(),
            decode_places: Some(&places),
            classes: Some(&pc),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let visited = pair::take_decode_partner_rows();
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (1, 1),
        "must pick P1/D1 when class 1 has only tried D0"
    );
    assert!(
        visited <= 2,
        "exhausted tried class 1 must allow early exit after 2 rows (visited {visited})"
    );

    // Case B: D0 (class 1, tried) has open breaker (fails Healthy) -> still exits after <= 2 rows.
    let mut decodes_down = decodes.clone();
    decodes_down[0].health.breaker_open = true;
    let _ = pair::take_decode_partner_rows();
    let decision_down = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(200)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes_down,
            table: pc.table(),
            decode_places: Some(&places),
            classes: Some(&pc),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let visited_down = pair::take_decode_partner_rows();
    let lead_down = decision_down
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_down.position,
            lead_down.pair.expect("decode").decode_position
        ),
        (1, 1)
    );
    assert!(
        visited_down <= 2,
        "open breaker on exhausted tried class 1 must still exit after 2 rows (visited {visited_down})"
    );

    // Case C: Tried sole class-1 decode sits at tail D63 while D0..D62 are class 2 -> 1 row.
    let head: Vec<u32> = (0..63).collect();
    let pc_tail = PartnerClasses::number(64, [&[63u32][..], head.as_slice()]);
    let prefills_tail: Vec<Candidate> = pc_tail
        .prefills()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 10 + i as u64, c, true))
        .collect();
    let decodes_tail: Vec<Candidate> = pc_tail
        .decodes()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 300 + i as u64, c, true))
        .collect();
    let places_tail: FxHashMap<WorkerId, u32> =
        decodes_tail.iter().map(|d| (d.id, d.position)).collect();
    let _ = pair::take_decode_partner_rows();
    let decision_tail = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(363)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_tail,
            decodes: &decodes_tail,
            table: pc_tail.table(),
            decode_places: Some(&places_tail),
            classes: Some(&pc_tail),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let visited_tail = pair::take_decode_partner_rows();
    let lead_tail = decision_tail
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_tail.position,
            lead_tail.pair.expect("decode").decode_position
        ),
        (1, 0)
    );
    assert!(
        visited_tail <= 1,
        "tail exhausted tried class must exit after opening class 2 on row 0 (visited {visited_tail})"
    );

    // Case D: Class 1 has 2 decodes (D0 tried, D1 untried full); D2..D63 are class 2 free -> 3 rows.
    let rest_two: Vec<u32> = (2..64).collect();
    let pc_two = PartnerClasses::number(64, [&[0u32, 1][..], rest_two.as_slice()]);
    let prefills_two: Vec<Candidate> = pc_two
        .prefills()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 10 + i as u64, c, true))
        .collect();
    let decodes_two: Vec<Candidate> = pc_two
        .decodes()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 400 + i as u64, c, i != 1))
        .collect();
    let places_two: FxHashMap<WorkerId, u32> =
        decodes_two.iter().map(|d| (d.id, d.position)).collect();
    let _ = pair::take_decode_partner_rows();
    let decision_two = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(400)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_two,
            decodes: &decodes_two,
            table: pc_two.table(),
            decode_places: Some(&places_two),
            classes: Some(&pc_two),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    let visited_two = pair::take_decode_partner_rows();
    let lead_two = decision_two
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_two.position,
            lead_two.pair.expect("decode").decode_position
        ),
        (1, 2)
    );
    assert!(
        visited_two <= 3,
        "exhausting class 1 on full D1 then opening class 2 on D2 must exit in 3 rows (visited {visited_two})"
    );
}

#[test]
fn a_pairs_retry_detects_duplicate_id_tried_decoder_after_class_exhaustion() {
    use crate::{
        engine::framework::pair_classes::PartnerClasses,
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasRoom),
            Box::new(NotTried),
        ],
        scorers: Vec::new(),
        picker: Box::new(Passthrough),
    };
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let row = |pos: u32, id: u64, class: u32, room: bool| Candidate {
        id: WorkerId(id),
        position: pos,
        pair_class: class,
        has_capacity: true,
        has_room: room,
        ..candidate(pos, 0)
    };
    let pc = PartnerClasses::number(4, [&[0u32][..], &[1u32, 2, 3][..]]);
    let prefills: Vec<Candidate> = pc
        .prefills()
        .iter()
        .enumerate()
        .map(|(i, &c)| row(i as u32, 10 + i as u64, c, true))
        .collect();
    // Duplicate WorkerId(203) rows disable decode_places while sharing class 2 with free D2.
    let decodes = [
        row(0, 201, pc.decodes()[0], false),
        row(1, 202, pc.decodes()[1], true),
        row(2, 203, pc.decodes()[2], true),
        row(3, 203, pc.decodes()[3], true),
    ];

    let _ = pair::take_decode_partner_rows();
    let decision = engine.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(203)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            table: pc.table(),
            decode_places: None,
            classes: Some(&pc),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let visited = pair::take_decode_partner_rows();
    let lead = decision
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (lead.position, lead.pair.expect("decode").decode_position),
        (1, 1),
        "duplicate-id tried decoder must still trigger retry steering to free P2/D2"
    );
    assert!(
        visited <= 3,
        "scan must stop as soon as tried membership is confirmed (visited {visited})"
    );
}

#[test]
fn a_pairs_retry_does_not_contaminate_ordered_soft_filter_on_unhealthy_first_partner() {
    use std::sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        Arc,
    };

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    #[derive(Debug)]
    struct FirstSeenClass {
        latched: Arc<AtomicU32>,
        retain_calls: Arc<AtomicUsize>,
    }

    impl Filter for FirstSeenClass {
        fn name(&self) -> &'static str {
            "first-seen-class"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            false
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            let _ = self.latched.compare_exchange(
                0,
                c.pair_class,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            c.pair_class == self.latched.load(Ordering::Relaxed)
        }

        fn retain(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            cx: &Constraints<'_>,
            kept: &mut Vec<u32>,
        ) {
            self.retain_calls.fetch_add(1, Ordering::Relaxed);
            kept.retain(|&i| self.keep(facts, &candidates[i as usize], cx));
        }
    }

    let make_engine = |latched: Arc<AtomicU32>, retain_calls: Arc<AtomicUsize>| {
        Engine::new(
            vec![
                Profile {
                    name: "prefill".into(),
                    filters: vec![
                        Box::new(Healthy),
                        Box::new(NotOverloaded),
                        Box::new(HasCapacity),
                        Box::new(NotTried),
                    ],
                    scorers: Vec::new(),
                    picker: Box::new(Passthrough),
                },
                Profile {
                    name: "decode".into(),
                    filters: vec![
                        Box::new(Healthy),
                        Box::new(NotOverloaded),
                        Box::new(HasRoom),
                        Box::new(FirstSeenClass {
                            latched,
                            retain_calls,
                        }),
                        Box::new(NotTried),
                    ],
                    scorers: Vec::new(),
                    picker: Box::new(Passthrough),
                },
            ],
            vec![Binding {
                decode_profile: Some(1),
                ..pair_binding()
            }],
            1,
            Needs::default(),
        )
    };
    let row = |pos: u32, id: u64, class: u32, room: bool, healthy: bool| {
        let mut c = Candidate {
            id: WorkerId(id),
            position: pos,
            pair_class: class,
            has_capacity: true,
            has_room: room,
            ..candidate(pos, 0)
        };
        c.health.healthy = healthy;
        c
    };

    // Case A: Sole first-partner prefill P3 is unhealthy; speculative first-partner pass must not
    // latch class 3 and leave full-table fallback to redial tried D1 on P1.
    let latched_a = Arc::new(AtomicU32::new(0));
    let calls_a = Arc::new(AtomicUsize::new(0));
    let engine_a = make_engine(Arc::clone(&latched_a), Arc::clone(&calls_a));
    let prefills_a = [
        row(0, 10, 1, true, true),
        row(1, 11, 2, true, true),
        row(2, 12, 3, true, false),
    ];
    let decodes_a = [
        row(0, 201, 1, true, true),
        row(1, 204, 1, false, true),
        row(2, 202, 2, true, true),
        row(3, 203, 3, true, true),
    ];
    let ends_a = [1, 2, 3];
    let classes_a = [1, 2, 3];
    let first_ends_a = [0, 0, 1];
    let first_classes_a = [3];
    let decision_a = engine_a.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_a,
            decodes: &decodes_a,
            table: PairTable::new(&ends_a, &classes_a),
            first: FirstPartners::new(&first_ends_a, &first_classes_a),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_a = decision_a
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_a.position,
            lead_a.pair.expect("decode").decode_position
        ),
        (1, 2),
        "unhealthy first-partner P3 must fall back cleanly to P2/D2 without redialing D1"
    );
    assert_eq!(latched_a.load(Ordering::Relaxed), 2);

    // Case B: Two unhealthy first-partner prefills P3 and P4 (firsts.len() > 1) must still avoid
    // contaminating FirstSeenClass before full-table fallback.
    let latched_b = Arc::new(AtomicU32::new(0));
    let calls_b = Arc::new(AtomicUsize::new(0));
    let engine_b = make_engine(Arc::clone(&latched_b), Arc::clone(&calls_b));
    let prefills_b = [
        row(0, 10, 1, true, true),
        row(1, 11, 2, true, true),
        row(2, 12, 3, true, false),
        row(3, 13, 4, true, false),
    ];
    let decodes_b = [
        row(0, 201, 1, true, true),
        row(1, 204, 1, false, true),
        row(2, 202, 2, true, true),
        row(3, 203, 3, true, true),
        row(4, 205, 4, true, true),
    ];
    let ends_b = [1, 2, 3, 4];
    let classes_b = [1, 2, 3, 4];
    let first_ends_b = [0, 0, 1, 2];
    let first_classes_b = [3, 4];
    let decision_b = engine_b.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_b,
            decodes: &decodes_b,
            table: PairTable::new(&ends_b, &classes_b),
            first: FirstPartners::new(&first_ends_b, &first_classes_b),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_b = decision_b
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_b.position,
            lead_b.pair.expect("decode").decode_position
        ),
        (1, 2),
        "multiple unhealthy first-partner prefills must fall back cleanly to P2/D2"
    );
    assert_eq!(latched_b.load(Ordering::Relaxed), 2);

    // Case C: When first-partner prefills P1 and P3 are healthy, evaluate only the first-partner
    // scope so non-first D2 does not contaminate FirstSeenClass and force a redial of D1.
    let latched_c = Arc::new(AtomicU32::new(0));
    let calls_c = Arc::new(AtomicUsize::new(0));
    let engine_c = make_engine(Arc::clone(&latched_c), Arc::clone(&calls_c));
    let prefills_c = [
        row(0, 10, 1, true, true),
        row(1, 11, 2, true, true),
        row(2, 12, 3, true, true),
    ];
    let first_ends_c = [1, 1, 2];
    let first_classes_c = [1, 3];
    let decision_c = engine_c.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_c,
            decodes: &decodes_a,
            table: PairTable::new(&ends_a, &classes_a),
            first: FirstPartners::new(&first_ends_c, &first_classes_c),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_c = decision_c
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_c.position,
            lead_c.pair.expect("decode").decode_position
        ),
        (2, 3),
        "healthy first-partner scope must prefer free P3/D3 without non-first D2 contamination"
    );
    assert_eq!(latched_c.load(Ordering::Relaxed), 3);
}

#[test]
fn a_pairs_retry_with_session_placement_keeps_ordered_soft_filter_in_first_partner_scope() {
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    };

    use crate::{
        policies::passthrough::Passthrough,
        stages::filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
    };

    #[derive(Debug)]
    struct FirstSeenClass(Arc<AtomicU32>);

    impl Filter for FirstSeenClass {
        fn name(&self) -> &'static str {
            "first-seen-class"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            false
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            let _ = self
                .0
                .compare_exchange(0, c.pair_class, Ordering::Relaxed, Ordering::Relaxed);
            c.pair_class == self.0.load(Ordering::Relaxed)
        }
    }

    #[derive(Debug)]
    struct BatchHealthy;

    impl Filter for BatchHealthy {
        fn name(&self) -> &'static str {
            "batch-healthy"
        }

        fn row_wise(&self) -> bool {
            false
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.health.healthy
        }
    }

    let make_engine = |latched: Arc<AtomicU32>,
                       sessions: Option<SessionRule>,
                       non_row_wise_prefill_hard: bool| {
        let mut prefill_filters: Vec<Box<dyn Filter>> = vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(HasCapacity),
            Box::new(NotTried),
        ];
        if non_row_wise_prefill_hard {
            prefill_filters.insert(0, Box::new(BatchHealthy));
        }
        Engine::new(
            vec![
                Profile {
                    name: "prefill".into(),
                    filters: prefill_filters,
                    scorers: Vec::new(),
                    picker: Box::new(Passthrough),
                },
                Profile {
                    name: "decode".into(),
                    filters: vec![
                        Box::new(Healthy),
                        Box::new(NotOverloaded),
                        Box::new(HasRoom),
                        Box::new(FirstSeenClass(latched)),
                        Box::new(NotTried),
                    ],
                    scorers: Vec::new(),
                    picker: Box::new(Passthrough),
                },
            ],
            vec![Binding {
                decode_profile: Some(1),
                sessions,
                ..pair_binding()
            }],
            1,
            Needs::default(),
        )
    };
    let row = |pos: u32, id: u64, class: u32, room: bool, healthy: bool| {
        let mut c = Candidate {
            id: WorkerId(id),
            position: pos,
            pair_class: class,
            has_capacity: true,
            has_room: room,
            ..candidate(pos, 0)
        };
        c.health.healthy = healthy;
        c
    };
    let delegated = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        sides: SessionSides::Prefill,
        ..SESSIONS
    };

    // Case A: Fresh delegated prefill session with healthy first-partner prefills P1 and P3.
    let latched_a = Arc::new(AtomicU32::new(0));
    let engine_a = make_engine(Arc::clone(&latched_a), Some(delegated), false);
    let prefills_a = [
        row(0, 10, 1, true, true),
        row(1, 11, 2, true, true),
        row(2, 12, 3, true, true),
    ];
    let decodes_a = [
        row(0, 201, 1, true, true),
        row(1, 204, 1, false, true),
        row(2, 202, 2, true, true),
        row(3, 203, 3, true, true),
    ];
    let ends_a = [1, 2, 3];
    let classes_a = [1, 2, 3];
    let first_ends_a = [1, 1, 2];
    let first_classes_a = [1, 3];
    let decision_a = engine_a.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            session_key: Identity::hashed(7),
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_a,
            decodes: &decodes_a,
            table: PairTable::new(&ends_a, &classes_a),
            first: FirstPartners::new(&first_ends_a, &first_classes_a),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_a = decision_a
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_a.position,
            lead_a.pair.expect("decode").decode_position
        ),
        (2, 3),
        "delegated prefill session must scope ordered soft filter to healthy first partners P3/D3"
    );
    assert_eq!(latched_a.load(Ordering::Relaxed), 3);

    // Case B: Delegated prefill session falls back cleanly when all first-partner prefills fail.
    let latched_b = Arc::new(AtomicU32::new(0));
    let engine_b = make_engine(Arc::clone(&latched_b), Some(delegated), false);
    let prefills_b = [
        row(0, 10, 1, true, true),
        row(1, 11, 2, true, true),
        row(2, 12, 3, true, false),
        row(3, 13, 4, true, false),
    ];
    let decodes_b = [
        row(0, 201, 1, true, true),
        row(1, 204, 1, false, true),
        row(2, 202, 2, true, true),
        row(3, 203, 3, true, true),
        row(4, 205, 4, true, true),
    ];
    let ends_b = [1, 2, 3, 4];
    let classes_b = [1, 2, 3, 4];
    let first_ends_b = [0, 0, 1, 2];
    let first_classes_b = [3, 4];
    let decision_b = engine_b.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            session_key: Identity::hashed(7),
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_b,
            decodes: &decodes_b,
            table: PairTable::new(&ends_b, &classes_b),
            first: FirstPartners::new(&first_ends_b, &first_classes_b),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_b = decision_b
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_b.position,
            lead_b.pair.expect("decode").decode_position
        ),
        (1, 2),
        "delegated session with unhealthy first-partner prefills must fall back to P2/D2"
    );
    assert_eq!(latched_b.load(Ordering::Relaxed), 2);

    // Case C: Non-row-wise prefill hard filter still scopes ordered decode filter to first partners.
    let latched_c = Arc::new(AtomicU32::new(0));
    let engine_c = make_engine(Arc::clone(&latched_c), None, true);
    let decision_c = engine_c.decide_pair(
        &RequestFacts {
            model: "m",
            tried: &[WorkerId(201)],
            ..RequestFacts::default()
        },
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills_a,
            decodes: &decodes_a,
            table: PairTable::new(&ends_a, &classes_a),
            first: FirstPartners::new(&first_ends_a, &first_classes_a),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let lead_c = decision_c
        .pick()
        .expect("pair")
        .targets
        .first()
        .expect("lead");
    assert_eq!(
        (
            lead_c.position,
            lead_c.pair.expect("decode").decode_position
        ),
        (2, 3),
        "non-row-wise prefill hard filter with open first partners must prefer P3/D3"
    );
    assert_eq!(latched_c.load(Ordering::Relaxed), 3);
}
