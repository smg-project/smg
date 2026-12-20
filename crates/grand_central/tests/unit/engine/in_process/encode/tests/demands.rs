use super::*;

fn side_of(decision: &Decision) -> Option<PairSide> {
    match decision {
        Decision::Shed(shed) => shed.side,
        _ => None,
    }
}

#[test]
fn an_encode_request_that_states_a_demand_is_held_to_it_a_list_at_a_time() {
    let mut host = Host::of(2, 2, 2);
    host.loads = Some(reports(0));
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let elsewhere = [
        ([false, false, false], (0, 0, 0)),
        ([true, false, false], (1, 0, 0)),
        ([false, true, false], (0, 1, 0)),
        ([false, false, true], (0, 0, 1)),
        ([true, true, true], (1, 1, 1)),
    ];
    for (first_elsewhere, (prefill, decode, encoder)) in elsewhere {
        for (list, elsewhere) in first_elsewhere.into_iter().enumerate() {
            host.says(list, |place| {
                on(if elsewhere && place == 0 { 8 } else { 7 })
            });
        }
        let (decision, at, encoders) = host.decide(said, &keys, None, &mut placed);
        let answered = (at, decode_of(&decision), encoders);
        assert_eq!(answered, (Some(prefill), Some(decode), vec![encoder]));
    }
    host.places = [Some(vec![0]), None];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

#[test]
fn a_list_the_demand_leaves_nobody_sheds_an_encode_request_under_that_demands_stage() {
    let mut host = Host::of(1, 1, 1);
    host.demands = Demands {
        references: References::Any,
        input_window: 100,
        decoding: 5,
        ..Demands::default()
    };
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let stating = |references: bool, window: u32, decoding: u8| FixedFacts {
        demands: DemandFacts {
            references,
            window,
            decoding,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    };
    let failing = [
        stating(false, 50, 0),
        stating(false, 0, 0),
        stating(false, 50, 0),
    ];
    let meeting = [
        stating(false, 100, 0),
        stating(false, 100, 5),
        stating(true, 50, 0),
    ];
    let (_, prefill, encoders) = {
        for (list, facts) in meeting.into_iter().enumerate() {
            host.says(list, |_| facts);
        }
        host.decide(said, &keys, None, &mut placed)
    };
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    for (list, facts) in failing.into_iter().enumerate() {
        host.says(list, |_| facts);
    }
    for (list, stage, side) in [
        (2, "encode-media", None),
        (0, "context-window", Some(PairSide::Prefill)),
        (1, "decoding", Some(PairSide::Decode)),
    ] {
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((gap(&decision), encoders.len()), (Some(stage), 0));
        assert_eq!(side_of(&decision), side, "{stage}");
        host.says(list, |_| meeting[list]);
    }
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
}

#[test]
fn a_request_with_no_item_is_held_to_its_demand_as_its_pair_alone() {
    let mut host = Host::of(2, 2, 1);
    host.loads = Some(reports(0));
    let said = (&[of(1)][..], &[1, 1][..]);
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let asked = || Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            attempt: 1,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                runtime: 7,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    let no_item = EncodeItems::default();
    host.says(2, |_| on(8));
    for list in 0..2 {
        host.says(list, |place| on(if place == 0 { 8 } else { 7 }));
    }
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let first = decision.pick().and_then(|pick| pick.targets.first());
    let prefill = first.map(|first| first.position);
    assert_eq!((prefill, decode_of(&decision)), (Some(1), Some(1)));
    assert!(
        placed.encoders().is_empty(),
        "a request with no item places none"
    );
    host.says(1, |_| on(8));
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(gap(&decision), Some("wires"));
    assert_eq!(gap(&decision), gap(&pair));
    assert_eq!(side_of(&decision), Some(PairSide::Decode));
    assert_eq!(side_of(&decision), side_of(&pair));
    host.says(0, |_| on(8));
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(side_of(&decision), Some(PairSide::Prefill));
    assert_eq!(side_of(&decision), side_of(&pair));
}

#[test]
fn a_pair_list_with_no_worker_is_answered_ahead_of_an_encode_requests_demand() {
    let asked = |attempt: u8| Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            attempt,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                runtime: 7,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    let named = |decision: &Decision| match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let keys = [Identity::plain("item")];
    let one_item = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for (prefills, decodes, side) in [(0, 2, PairSide::Prefill), (2, 0, PairSide::Decode)] {
        let mut host = Host::of(prefills, decodes, 1);
        host.says(usize::from(prefills == 0), |_| on(8));
        host.says(2, |_| on(7));
        let (encoders, classes) = ([of(1)], vec![1; prefills]);
        let lists = host.lists((&encoders[..], &classes[..]));
        let now = Instant::now();
        for (items, attempt) in [(EncodeItems::default(), 1), (one_item, 0)] {
            let said = format!("{side:?}, {} item", items.keys.len());
            let pair = lists
                .pair
                .decide(&host.engine, None, now, &mut asked(attempt), None);
            let over_none = (ShedReason::NoEndpoints, "none", Some(side));
            assert_eq!(named(&pair), Some(over_none), "{said}: its pair alone");
            let (mut placed, mut request) = (EncodePlaced::new(), asked(attempt));
            let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
            assert_eq!(decision, pair, "{said}");
            assert!(placed.encoders().is_empty(), "{said}: no key stays placed");
        }
        host.says(2, |_| on(8));
        let lists = host.lists((&encoders[..], &classes[..]));
        let (mut placed, mut request) = (EncodePlaced::new(), asked(0));
        let decision = lists.decide(&host.engine, None, now, &mut request, one_item, &mut placed);
        let encoders_first = (ShedReason::NoEndpoints, "encoders", None);
        assert_eq!(named(&decision), Some(encoders_first), "{side:?}");
    }
}

#[test]
fn a_requests_vision_is_its_encoders_to_meet_where_it_has_items() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let asked = || Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                vision: true,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    let lists = host.lists(said);
    let with_item = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let decision = lists.decide(
        &host.engine,
        None,
        now,
        &mut asked(),
        with_item,
        &mut placed,
    );
    assert!(decision.pick().is_some(), "not a pick: {decision:?}");
    assert_eq!(placed.encoders().len(), 1);
    let no_item = EncodeItems::default();
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(gap(&decision), Some("vision"));
    assert_eq!(gap(&decision), gap(&pair));
    assert!(placed.encoders().is_empty(), "no key stays placed");
}

#[test]
fn a_demand_for_the_media_alone_judges_no_side_of_the_requests_pair() {
    // A place no list holds: the mark of a list that was not written.
    const MARK: u32 = u32::MAX;
    let pushing = Enc::on(0).pushing().processing(false);
    let encoders = [pushing.seeing(), pushing];
    let narrow = |_: usize| FixedFacts {
        demands: DemandFacts {
            window: 512,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    };
    let mut host = Host::of(1, 1, 2);
    host.says(0, narrow);
    host.says(1, narrow);
    host.says(2, |place| encoders[place].fixed());
    let fleet = (host, encoders.map(Enc::facts));
    let judged = |media: (bool, bool), demands: Demands| {
        BUFFERS.with_borrow_mut(|buffers| buffers.meeting = [vec![MARK], vec![MARK]]);
        let answer = answered(&fleet, media, demands);
        let sides = BUFFERS.with_borrow(|buffers| {
            let [prefills, decodes] = &buffers.meeting;
            [prefills.as_slice() != [MARK], decodes.as_slice() != [MARK]]
        });
        (sides, answer)
    };
    let (image, both) = ((true, false), (true, true));
    let none = Demands::default();
    let pixels = Demands {
        vision: true,
        ..none
    };
    assert_eq!(judged(image, pixels), ([false, false], Ok(0)), "vision");
    let any = Demands {
        references: References::Any,
        ..pixels
    };
    let neither = ([false, false], Ok(0));
    assert_eq!(judged(both, any), neither, "vision and references");
    let budget = Demands {
        output_window: 1_024,
        ..pixels
    };
    let decodes = ([false, true], Err("context-window"));
    assert_eq!(judged(image, budget), decodes, "a budget: the decodes");
    let prompt = Demands {
        input_window: 1_024,
        ..pixels
    };
    let each = ([true, true], Err("context-window"));
    assert_eq!(judged(image, prompt), each, "the input: each side");
}

#[test]
fn an_unmet_demand_of_the_media_says_the_encode_passs_own_word() {
    let mut host = Host::of(1, 1, 1);
    host.says(2, |_| FixedFacts::default());
    host.images = true;
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let mut word = |host: &Host, demands: Demands, references: bool| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                media: MediaCounts {
                    images: u16::from(!references),
                    ..MediaCounts::NONE
                },
                ..RequestFacts::default()
            },
            constraints: Constraints {
                demands,
                ..Constraints::default()
            },
        };
        let items = EncodeItems {
            keys: &keys,
            references,
            ..EncodeItems::default()
        };
        let lists = host.lists(said);
        let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
        assert!(placed.encoders().is_empty(), "no key is placed");
        gap(&decision)
    };
    let (none, vision) = (
        Demands::default(),
        Demands {
            vision: true,
            ..Demands::default()
        },
    );
    assert_eq!(word(&host, none, false), Some("encode-vision"));
    assert_eq!(word(&host, vision, false), Some("encode-vision"));
    let referring = |references: References| Demands {
        references,
        ..Demands::default()
    };
    assert_eq!(word(&host, none, true), Some("encode-media"));
    for references in [References::Any, References::Caller, References::Worker] {
        assert_eq!(
            word(&host, referring(references), true),
            Some("encode-media")
        );
    }
    host.says(2, |_| FixedFacts {
        demands: DemandFacts {
            references: true,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    });
    let callers = referring(References::Caller);
    assert_eq!(word(&host, callers, true), Some("encode-media"));
}

#[test]
fn an_encoder_off_the_requests_runtime_is_no_encoder_of_the_request() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, both) = ((true, false), (false, true), (true, true));
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8).seeing()]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    let seeing = fleet((7, 7), [Enc::on(7), Enc::on(7).seeing()]);
    assert_eq!(answered(&seeing, image, seven), Ok(1));
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).pushing().processing(false)]);
    assert_eq!(answered(&far, both, seven), Err("encode-media"));
    assert_eq!(answered(&far, reference, seven), Err("ec-compatible"));
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).processing(false)]);
    assert_eq!(answered(&far, reference, seven), Err("encode-media"));
}

#[test]
fn a_demand_for_the_media_is_named_in_the_passs_order() {
    let both = (true, true);
    let apart = fleet(
        (0, 0),
        [Enc::on(0).pushing().processing(false), Enc::on(0).seeing()],
    );
    let stated = Demands {
        vision: true,
        references: References::Any,
        ..Demands::default()
    };
    let none = Demands::default();
    assert_eq!(answered(&apart, both, none), Err("encode-vision"));
    assert_eq!(answered(&apart, both, stated), Err("encode-vision"));
    let pinned = fleet(
        (0, 0),
        [
            Enc::on(0).pushing().processing(false).seeing(),
            Enc::on(0).pushing().processing(true),
        ],
    );
    let callers = Demands {
        references: References::Caller,
        ..Demands::default()
    };
    assert_eq!(answered(&pinned, both, callers), Err("encode-vision"));
    let any = Demands {
        references: References::Any,
        ..Demands::default()
    };
    assert_eq!(answered(&pinned, both, any), Ok(0));
    let own = fleet((0, 0), [Enc::on(0).pushing().processing(false), Enc::on(0)]);
    assert_eq!(answered(&own, both, callers), Err("encode-media"));
}

#[test]
fn no_encoder_on_the_requests_runtime_is_named_by_what_stands_registered() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, bare) = ((true, false), (false, true), (false, false));
    let plain = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&plain, image, seven), Err("encode-media"));
    assert_eq!(answered(&plain, bare, seven), Err("encoders"));
    let pushing = fleet((7, 7), [Enc::on(8).seeing().pushing(), Enc::on(8)]);
    assert_eq!(answered(&pushing, image, seven), Err("ec-compatible"));
    assert_eq!(answered(&pushing, bare, seven), Err("ec-compatible"));
    let pinned = Demands {
        references: References::Caller,
        ..seven
    };
    let callers = fleet((7, 7), [Enc::on(8).pushing().processing(true), Enc::on(8)]);
    assert_eq!(answered(&callers, reference, pinned), Err("ec-compatible"));
    let own = fleet((7, 7), [Enc::on(8).pushing().processing(false), Enc::on(8)]);
    assert_eq!(answered(&own, reference, pinned), Err("encode-media"));
}

#[test]
fn a_side_its_demand_leaves_nobody_is_said_behind_the_encoders_answers() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    let blind = fleet((8, 7), [Enc::on(7), Enc::on(7)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    let far = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    let down = fleet((8, 7), [Enc::on(7).seeing(), Enc::on(7).seeing()]);
    for place in 0..2 {
        down.0.worker(2, place).set_status(WorkerStatus::NotReady);
    }
    assert_eq!(answered(&down, image, seven), Err("encoders"));
    for pair in [(8, 7), (7, 8)] {
        let open = fleet(pair, [Enc::on(7).seeing(), Enc::on(7)]);
        assert_eq!(answered(&open, image, seven), Err("wires"), "{pair:?}");
    }
    let whole = fleet((7, 7), [Enc::on(7).seeing(), Enc::on(7)]);
    assert_eq!(answered(&whole, image, seven), Ok(0));
}

#[test]
fn a_hosts_places_for_the_encoders_stand_beside_a_demand() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    let mut held = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    held.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&held, image, seven), Err("places"));
    held.0.encoder_places = Some(vec![1]);
    assert_eq!(answered(&held, image, seven), Ok(1));
    let mut far = fleet((7, 7), [Enc::on(8), Enc::on(8).seeing()]);
    far.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    let mut both = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    both.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&both, image, seven), Err("wires"));
}

#[test]
fn a_demand_leaves_what_a_host_states_beside_each_list_as_it_stands() {
    let mut host = Host::of(2, 2, 2);
    host.loads = Some(reports(0));
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let mut at = |host: &Host| {
        let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        ((prefill, decode_of(&decision)), encoders)
    };
    assert_eq!(at(&host), ((Some(0), Some(0)), vec![0]));
    host.encoder_vetoes = [vec![0], Vec::new()];
    assert_eq!(at(&host), ((Some(0), Some(0)), vec![1]));
    host.encoder_vetoes = Default::default();
    host.vetoes = [Default::default(), [vec![0], Vec::new()]];
    assert_eq!(at(&host), ((Some(0), Some(1)), vec![0]));
    host.vetoes = Default::default();
    host.says(1, |place| on(if place == 0 { 8 } else { 7 }));
    host.places = [None, Some(vec![0])];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

#[test]
fn a_stage_of_the_encode_profile_reads_the_encoders_hold_under_a_demand() {
    let handed = Handed::default();
    let kept = (Arc::clone(&handed), Arc::new(Mutex::new(false)));
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-vetoes", move || {
            Box::new(ReadsVetoes(Arc::clone(&kept.0), Arc::clone(&kept.1)))
        })
        .expect("a free filter name");
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let mut host = filtering("reads-vetoes", true, &catalog, 2);
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    host.encoder_vetoes = [vec![1], vec![1]];
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for demands in [Demands::default(), seven] {
        host.demands = demands;
        let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(encoders.len(), 1, "{demands:?}");
        let read = std::mem::take(&mut *handed.lock());
        assert_eq!(read, [(vec![1], vec![1])], "{demands:?}");
    }
}

#[test]
fn a_demand_beside_what_the_lists_do_not_decide_is_answered_as_a_pairs() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let stating = |constraints: Constraints<'static>| Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands,
            ..constraints
        },
    };
    let hint = Constraints {
        subset_hint: Some(0),
        ..Constraints::default()
    };
    let own_places = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let own_mask = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    let lists = host.lists(said);
    let mut answer = |constraints| {
        let mut request = stating(constraints);
        let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
        let pair = lists
            .pair
            .decide(&host.engine, None, now, &mut stating(constraints), None);
        assert!(placed.encoders().is_empty(), "no key stays placed");
        let named = |decision: &Decision| match decision {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("not shed: {other:?}"),
        };
        assert_eq!(named(&decision), named(&pair));
        named(&decision)
    };
    assert_eq!(answer(hint), (ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!(answer(own_places), (ShedReason::PolicyDeclined, "places"));
    assert_eq!(answer(own_mask), (ShedReason::PolicyDeclined, "places"));
}
