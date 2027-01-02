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
fn power_of_two_behind_prefix_affinity_keeps_prefix_hits_sticky_and_breaks_cold_herding() {
    use crate::engine::view::{AffinityFacts, LoadRow, Role};

    let mut spec = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair presets");
    spec.profiles
        .get_mut("prefill")
        .expect("prefill profile")
        .pick = "power-of-two".into();
    let engine = spec
        .validate()
        .expect("cache_aware + power-of-two validates");

    let mut prefills: Vec<Candidate> = (0..12u32)
        .map(|at| {
            let mut c = candidate(at, 0);
            c.id = WorkerId(100 + u64::from(at));
            c.role = Role::Prefill;
            c.pair_class = 1;
            c.has_capacity = true;
            let (running, queued) = match at {
                3 => (0, 0),
                11 => (8, 4),
                _ => (1, 0),
            };
            c.load = Some(LoadRow {
                running,
                queued,
                ..LoadRow::default()
            });
            c
        })
        .collect();
    let mut decodes = vec![candidate(0, 0)];
    decodes[0].id = WorkerId(200);
    decodes[0].role = Role::Decode;
    decodes[0].pair_class = 1;
    decodes[0].has_room = true;

    let decide = |prefills: &[Candidate], affinity: &[AffinityFacts], seed: u64| {
        let facts = RequestFacts {
            model: "m",
            prompt_tokens: 256,
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            PairPools {
                prefills,
                decodes: &decodes,
                prefill_affinity: affinity,
                ..PairPools::default()
            },
            &Constraints::default(),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .expect("a pair pick")
            .targets
            .first()
            .expect("prefill target")
            .position
    };

    // 1. Warm prefix hit on worker 7 must remain sticky across every seed.
    let mut warm = vec![AffinityFacts::default(); prefills.len()];
    warm[7].overlap_blocks = 16;
    for seed in 0..64u64 {
        assert_eq!(
            decide(&prefills, &warm, seed),
            7,
            "seed {seed}: prefix holder must stay sticky under power-of-two"
        );
    }

    // 2. Cold/uncached burst across identical snapshots must break herding onto idle worker 3
    // while still avoiding heavily queued worker 11.
    let cold = vec![AffinityFacts::default(); prefills.len()];
    let mut counts = [0u32; 12];
    for seed in 0..64u64 {
        counts[decide(&prefills, &cold, seed) as usize] += 1;
    }
    let distinct = counts.iter().filter(|&&n| n > 0).count();
    assert!(
        counts[3] < 40 && distinct >= 4,
        "cold bursts must spread across prefills instead of herding onto worker 3: {counts:?}"
    );
    assert!(
        counts[11] < 8,
        "power-of-two should still avoid heavily queued worker 11: {counts:?}"
    );

    // 3. Spilled prefix holder must fall back to power-of-two across unspilled workers.
    prefills[7].in_flight = 200;
    let mut spilled = [0u32; 12];
    for seed in 0..64u64 {
        spilled[decide(&prefills, &warm, seed) as usize] += 1;
    }
    assert_eq!(
        spilled[7], 0,
        "over-gate prefix holder must spill: {spilled:?}"
    );
    let spilled_distinct = spilled.iter().filter(|&&n| n > 0).count();
    assert!(
        spilled[3] < 40 && spilled_distinct >= 4,
        "spilled requests must spread instead of herding onto worker 3: {spilled:?}"
    );

    // 4. Multiple tied prefix holders remain sticky to the holder set while breaking herding.
    prefills[7].in_flight = 0;
    let mut shared = vec![AffinityFacts::default(); prefills.len()];
    for holder in [1, 3, 7, 9] {
        shared[holder].overlap_blocks = 16;
    }
    let mut shared_counts = [0u32; 12];
    for seed in 0..64u64 {
        let picked = decide(&prefills, &shared, seed) as usize;
        assert!(
            [1, 3, 7, 9].contains(&picked),
            "seed {seed}: must stay within deepest prefix holders, picked {picked}"
        );
        shared_counts[picked] += 1;
    }
    assert!(
        shared_counts[3] < 48 && shared_counts.iter().filter(|&&n| n > 0).count() >= 3,
        "tied prefix holders should also break herding onto idle holder 3: {shared_counts:?}"
    );
}
