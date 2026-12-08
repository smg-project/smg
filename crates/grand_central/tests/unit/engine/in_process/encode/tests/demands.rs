//! Cases of an encode request that states a hard demand: each list held to
//! its part of it, the parts that are the encoders' to meet, the words
//! and the order a gap is named by, and what stands beside a demand as
//! beside none.

use super::*;

/// The side of a pair a decision's shed names.
fn side_of(decision: &Decision) -> Option<PairSide> {
    match decision {
        Decision::Shed(shed) => shed.side,
        _ => None,
    }
}

/// An encode request that states a hard demand is held to it a list at a
/// time, as a pair's own request is a side at a time
/// ([`PairLists::decide`]). The request stays on runtime 7. The worker at
/// place 0 of each list reports the shorter queue, so a list every worker
/// of which is on that runtime answers there, and a list whose first worker
/// is on another answers with its second. A list held to places that hold
/// no worker on the runtime sheds the request under the runtime's stage.
///
/// The classic router holds an encode request's encoders and its pair to
/// the wire the request is pinned to
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2505`,
/// `:2565` and `:2589` on main 6ac213f53).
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
    // A side is judged among the places its host states for it. The host
    // holds the request to the first prefill, which is on another runtime:
    // no prefill at its places is on the request's.
    host.places = [Some(vec![0]), None];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

/// Each list is held to its part of the demand, and a list the demand
/// leaves nobody sheds the request with no endpoint: the encoders' first,
/// under the encode pass's own word, then a side of the pair under the
/// stage of the demand that took its last worker, the prefills' and then
/// the decodes'. A side of the pair is the side the shed names, as its
/// pair alone names it, and the encoders' shed names none. No key stays
/// placed.
///
/// The request carries an item. Its references are its encoders' to meet
/// and no side's of its pair: an encoder takes the media. Its windows are
/// its pair's to meet and no encoder's, and the way its constraint was
/// decided is its decode's alone, as for a pair's own request.
///
/// The classic router holds an encoder to the request's wire, its media
/// and its handoff, and the encoders alone to the media
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2504-2512`
/// and `:2544` on main 6ac213f53). It holds no list of a first attempt to
/// a context window (`EpdDemands`, `:2671-2676`): the engine holds the
/// pair's sides to a window its caller states, so what a gateway states
/// for an encode request is its own to settle.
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
    // What each list's one worker states: whether it processes references,
    // its window, and how it decides a constraint.
    let stating = |references: bool, window: u32, decoding: u8| FixedFacts {
        demands: DemandFacts {
            references,
            window,
            decoding,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    };
    // No worker meets what its list is held to. Each fails one demand, and
    // states what would fail every demand its list is not held to.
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
    // The encoders', the prefills', the decodes': each list in turn is
    // given the worker that meets its demand.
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

/// A request with no item takes no encoder: its pair's two lists are held
/// to its demand as a pair's own request holds them, and no encoder is
/// judged. Such a request is a retry behind its encoders. So where no
/// encoder is on the request's runtime it is placed on its pair all the
/// same, and where a side of its pair holds no worker on that runtime it
/// is shed as its pair alone is, for the same side.
///
/// The classic router decides a retry of an encode request as its pair
/// alone, on the wire of the plan it kept
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:772-775`
/// on main 6ac213f53).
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
    // The one encoder is on another runtime, and so is each side's first
    // worker.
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
    // No decode is on the request's runtime.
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
    // No prefill is on it either: the prefills' side is named first.
    host.says(0, |_| on(8));
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(side_of(&decision), Some(PairSide::Prefill));
    assert_eq!(side_of(&decision), side_of(&pair));
}

/// One list of an encode request's pair that holds no worker is answered
/// ahead of the request's demand, as its pair alone answers it: one side
/// alone is no pair. Where a hard demand leaves the other list nobody the
/// request is shed as its pair alone is, by reason, by stage and by side:
/// over no candidate and for the side of the list with no worker, and not
/// under the demand's stage for the side the demand left nobody. So it is
/// with no item and with one, behind the encoders' own answers: where no
/// encoder takes the item, the request is shed for its encoders first,
/// and that refusal names no side.
///
/// The gateway's own pair selection names a role with no worker at all
/// ahead of its filter, the prefill's and then the decode's (`pair_pass`
/// in `model_gateway/src/routers/common/placement.rs`: its two tests of
/// `prefill_pool` and of `decode_pool` for a role with no worker).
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
    // A refusal's reason, its stage and the side it names.
    let named = |decision: &Decision| match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let keys = [Identity::plain("item")];
    let one_item = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // No prefill at all, then no decode at all. The other list's two
    // workers are on another runtime than the request's, and the one
    // encoder is on it: it takes the item.
    for (prefills, decodes, side) in [(0, 2, PairSide::Prefill), (2, 0, PairSide::Decode)] {
        let mut host = Host::of(prefills, decodes, 1);
        host.says(usize::from(prefills == 0), |_| on(8));
        host.says(2, |_| on(7));
        let (encoders, classes) = ([of(1)], vec![1; prefills]);
        let lists = host.lists((&encoders[..], &classes[..]));
        let now = Instant::now();
        // A request with no item is a retry behind its encoders.
        for (items, attempt) in [(EncodeItems::default(), 1), (one_item, 0)] {
            let said = format!("{side:?}, {} item", items.keys.len());
            let pair = lists
                .pair
                .decide(&host.engine, None, now, &mut asked(attempt), None);
            // A pair's first decision over no candidate is emptied by no stage.
            let over_none = (ShedReason::NoEndpoints, "none", Some(side));
            assert_eq!(named(&pair), Some(over_none), "{said}: its pair alone");
            let (mut placed, mut request) = (EncodePlaced::new(), asked(attempt));
            let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
            // The refusal whole, its trace too.
            assert_eq!(decision, pair, "{said}");
            assert!(placed.encoders().is_empty(), "{said}: no key stays placed");
        }
        // The one encoder on another runtime than the request's takes no
        // item of it: the encoders' own answer stands first, under the
        // encode pass's own word.
        host.says(2, |_| on(8));
        let lists = host.lists((&encoders[..], &classes[..]));
        let (mut placed, mut request) = (EncodePlaced::new(), asked(0));
        let decision = lists.decide(&host.engine, None, now, &mut request, one_item, &mut placed);
        let encoders_first = (ShedReason::NoEndpoints, "encoders", None);
        assert_eq!(named(&decision), Some(encoders_first), "{side:?}");
    }
}

/// A request's vision is its encoders' to meet where it carries items, and
/// its pair's where it carries none. The first encoder takes images, and no
/// worker of the pair does. With an item the request is placed: an encoder
/// takes its media, and the pair what the encoder hands on. With no item
/// its pair is held to the demand as a pair's own, and is shed under the
/// demand's stage.
///
/// The classic router holds an encoder to the request's media and no side
/// of the pair
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2506`
/// and `:2544` on main 6ac213f53).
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

/// Where an encode request that carries an item is decided as one, a
/// demand whose every part is the encoders' to meet judges no side of its
/// pair. Its vision and its references are its encoders': the pair's
/// sides are held to the rest ([`Demands::beside_encoders`]), which then
/// states nothing, and neither side is judged. A completion's bound
/// beside them judges the decodes alone, and the input's bound each side.
///
/// A side that is judged is walked where a worker of its list may fail
/// its part, and then writes the places it keeps into its decision's
/// list for it: the thread's list here, where no decision is asked
/// inside another. A side whose every worker meets its part by the
/// list's own entry is not walked. So a list that still holds its mark
/// tells a side this decision's demand did not walk. The pair's two
/// workers state a window under the bounds asked: a side those bounds
/// judge is walked and keeps nobody, and the request is shed under the
/// window's stage.
#[test]
fn a_demand_for_the_media_alone_judges_no_side_of_the_requests_pair() {
    // A place no list holds: the mark of a list that was not written.
    const MARK: u32 = u32::MAX;
    // Both encoders push with their role and process references by their
    // own pipeline. The first takes images. The prefill and the decode
    // each state a window of 512, under the bounds asked here.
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
    // The sides of the pair one decision's demand judged, the prefills'
    // and then the decodes', and the place of the encoder its item went
    // to.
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

/// A host hears the encode pass's own two words for the encoders' media,
/// whether it states the demand or not. The encode pass tests an encoder's
/// vision and its media from the request's own facts, and holds an encoder
/// to a demand for either by the same one test: `encode-vision` where no
/// encoder takes images, `encode-media` where none processes media by
/// reference.
///
/// The classic router has one refusal for each of the two, read from its
/// encoders' membership
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2520-2531`
/// and `:2538-2539` on main 6ac213f53).
#[test]
fn an_unmet_demand_of_the_media_says_the_encode_passs_own_word() {
    let mut host = Host::of(1, 1, 1);
    // No encoder takes images, and none processes media by reference.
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
    // An encoder that processes such media by a pipeline of its own meets
    // no demand for its caller's pipeline: the word is the same.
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

/// An encoder off the runtime a request stays on is no encoder of that
/// request: the encode pass keeps the runtime in its one test of an
/// encoder, as the rest of the request's wire. What the fleet lacks is
/// then named in the pass's own order over the encoders, and no place of
/// the encoder list is cut ahead of the pass.
///
/// The classic router holds an encoder to the request's wire in its one
/// test of an encoder
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2576`
/// on main ccc411cf0) and names what its encoders lack a rung at a time
/// (`:2587-2613`). Each state below names its rung.
#[test]
fn an_encoder_off_the_requests_runtime_is_no_encoder_of_the_request() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, both) = ((true, false), (false, true), (true, true));
    // Rung 2 (`:2591-2602`): the encoder on the runtime would take the
    // request but for its image. The one that takes images is on another
    // runtime.
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8).seeing()]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // The same rung where no encoder takes images.
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // Both on the runtime: the item goes to the one that takes images.
    let seeing = fleet((7, 7), [Enc::on(7), Enc::on(7).seeing()]);
    assert_eq!(answered(&seeing, image, seven), Ok(1));
    // Rung 4 (`:2609-2610`), for an image whose item is a reference. The
    // encoder on the runtime lacks more than vision: it processes no
    // reference. The pushing encoder on another runtime processes them and
    // takes no image, so it does not take the media (`:2606`).
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).pushing().processing(false)]);
    assert_eq!(answered(&far, both, seven), Err("encode-media"));
    // Rung 3 (`:2603-2608`), for a reference alone: that pushing encoder
    // takes the media, and the rung reads no wire.
    assert_eq!(answered(&far, reference, seven), Err("ec-compatible"));
    // Rung 4: an encoder that processes references and does not push is no
    // pushing encoder for rung 3. The classic router's rendezvous encoder
    // takes no reference, whatever it states (`:2580`).
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).processing(false)]);
    assert_eq!(answered(&far, reference, seven), Err("encode-media"));
}

/// A demand for the media is named in the pass's order, each part of it
/// with the request's own facts: where an encoder would take the request
/// but for its images, the images are named, whether the request states
/// its vision and its references as demands or not.
///
/// The classic router lifts vision first
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2591-2602`
/// on main ccc411cf0), ahead of its refusal for the media (`:2609-2610`).
/// Its test of the media asks the references, the pipeline's pin and then
/// vision (`MediaDemands::accepts`, `:1566-1568` and `:1575-1577`).
#[test]
fn a_demand_for_the_media_is_named_in_the_passs_order() {
    let both = (true, true);
    // The first encoder pushes with its role, processes references and
    // takes no image. The second is a rendezvous encoder that takes
    // images: it takes no reference (`:2580`).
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
    // THE PIN. Both encoders push with their role and process references:
    // the first by its own pipeline, and it takes images, the second by
    // its caller's, and it takes none. A request whose references are held
    // to its caller's pipeline (the classic router's `PipelinePin::Only`,
    // `:1586`) leaves the second alone, which would take it but for its
    // image (`:1567`, then `:1576`).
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
    // Under no pin the first takes the request.
    let any = Demands {
        references: References::Any,
        ..Demands::default()
    };
    assert_eq!(answered(&pinned, both, any), Ok(0));
    // No encoder on the pin's side: the one that processes references by
    // its own pipeline would not take the request with its image lifted
    // either, and it does not take the media. Rung 4 (`:2609-2610`).
    let own = fleet((0, 0), [Enc::on(0).pushing().processing(false), Enc::on(0)]);
    assert_eq!(answered(&own, both, callers), Err("encode-media"));
}

/// Where no encoder is on the runtime a request stays on, the gap is named
/// by the rest of the pass's order, which reads no wire: a pushing encoder
/// that takes the media, then the media the request names, then the
/// encoders.
///
/// The classic router's last three rungs
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2603-2613`
/// on main ccc411cf0). Its rung for a pushing encoder asks whether the
/// encoder takes the media (`:2606`, `MediaDemands::accepts`,
/// `:1575-1577`), and reads no wire and no role.
#[test]
fn no_encoder_on_the_requests_runtime_is_named_by_what_stands_registered() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, bare) = ((true, false), (false, true), (false, false));
    // No encoder pushes. Rung 4 (`:2609-2610`) for a request of an image,
    // and rung 5 (`:2611-2612`) for one that names no media: it holds no
    // image, its item is no reference, and it states no pin.
    let plain = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&plain, image, seven), Err("encode-media"));
    assert_eq!(answered(&plain, bare, seven), Err("encoders"));
    // An encoder pushes and takes images. Rung 3 (`:2603-2608`) for the
    // image, and for the request that names no media too: under no pin
    // every encoder takes such a request (`:1566-1568`, `:1575-1577`).
    let pushing = fleet((7, 7), [Enc::on(8).seeing().pushing(), Enc::on(8)]);
    assert_eq!(answered(&pushing, image, seven), Err("ec-compatible"));
    assert_eq!(answered(&pushing, bare, seven), Err("ec-compatible"));
    // UNDER A PIN, the request's references held to its caller's pipeline
    // (the classic router's `PipelinePin::Only`, `:1586`), a pushing
    // encoder answers rung 3 on the pin's side alone (`:1567`).
    let pinned = Demands {
        references: References::Caller,
        ..seven
    };
    let callers = fleet((7, 7), [Enc::on(8).pushing().processing(true), Enc::on(8)]);
    assert_eq!(answered(&callers, reference, pinned), Err("ec-compatible"));
    // On the other side it takes no such media, and the request names
    // some: rung 4 (`:1570-1572`).
    let own = fleet((7, 7), [Enc::on(8).pushing().processing(false), Enc::on(8)]);
    assert_eq!(answered(&own, reference, pinned), Err("encode-media"));
}

/// A side of the pair that a demand leaves nobody is said behind every
/// answer for the encoders and ahead of the pair's own: a gap of the
/// encoders' membership first, then encoders none of which is open, then
/// the side's stage. No key is placed.
///
/// The classic router answers its encoders
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2587-2613`
/// on main ccc411cf0) ahead of the pairs (`:2635-2645`) and of the pair's
/// pick (`:2655`).
#[test]
fn a_side_its_demand_leaves_nobody_is_said_behind_the_encoders_answers() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    // The one prefill is on another runtime than the request's. Rung 2
    // (`:2591-2602`): the encoders on the runtime take no image.
    let blind = fleet((8, 7), [Enc::on(7), Enc::on(7)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // Rung 4 (`:2609-2610`): no encoder is on the runtime either.
    let far = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    // Rung 1 (`:2589-2590`): the encoders on the runtime take the request
    // and none is ready.
    let down = fleet((8, 7), [Enc::on(7).seeing(), Enc::on(7).seeing()]);
    for place in 0..2 {
        down.0.worker(2, place).set_status(WorkerStatus::NotReady);
    }
    assert_eq!(answered(&down, image, seven), Err("encoders"));
    // An encoder is open: the side's stage, the prefills' and the decodes'.
    for pair in [(8, 7), (7, 8)] {
        let open = fleet(pair, [Enc::on(7).seeing(), Enc::on(7)]);
        assert_eq!(answered(&open, image, seven), Err("wires"), "{pair:?}");
    }
    // Both sides on the runtime: the item goes to the open encoder.
    let whole = fleet((7, 7), [Enc::on(7).seeing(), Enc::on(7)]);
    assert_eq!(answered(&whole, image, seven), Ok(0));
}

/// A host's places for the encoders stand beside a demand as beside none.
/// The pass reads every encoder for what the model takes, and the places
/// for what this request may reach. An encoder at the places that does not
/// meet the demand, beside one outside them that meets it and takes the
/// request, holds the request off every encoder that takes it. Where no
/// encoder meets the demand, the gap of the membership stands whatever the
/// places are. A side the demand leaves nobody is said ahead of the
/// encoders' places, as a gap of the pair's membership is.
///
/// The classic router states no places of an encoder list, so it has no
/// line for the first state. The last is its rung 4
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2609-2610`
/// on main ccc411cf0).
#[test]
fn a_hosts_places_for_the_encoders_stand_beside_a_demand() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    // The host holds the request to the first encoder, which takes images
    // on another runtime. The second takes them on the request's.
    let mut held = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    held.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&held, image, seven), Err("places"));
    // Held to the second, the item goes there.
    held.0.encoder_places = Some(vec![1]);
    assert_eq!(answered(&held, image, seven), Ok(1));
    // No encoder is on the request's runtime.
    let mut far = fleet((7, 7), [Enc::on(8), Enc::on(8).seeing()]);
    far.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    // The one prefill is on another runtime, and the host holds the request
    // off the encoder that takes it: the side's stage is said first.
    let mut both = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    both.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&both, image, seven), Err("wires"));
}

/// A demand leaves what a host states beside each list as it stands. The
/// encoders' mask and the decodes' are read under a demand as under none,
/// and the decodes are judged among the places their host states. The
/// worker at place 0 of each list reports the shorter queue, so with no
/// veto the pair and the encoder are of that place.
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
    // The first encoder is masked: the key moves alone.
    host.encoder_vetoes = [vec![0], Vec::new()];
    assert_eq!(at(&host), ((Some(0), Some(0)), vec![1]));
    host.encoder_vetoes = Default::default();
    // The first decode is masked: the decode moves alone.
    host.vetoes = [Default::default(), [vec![0], Vec::new()]];
    assert_eq!(at(&host), ((Some(0), Some(1)), vec![0]));
    host.vetoes = Default::default();
    // The host holds the request to the first decode, and the second alone
    // is on its runtime: no decode at its places meets the demand.
    host.says(1, |place| on(if place == 0 { 8 } else { 7 }));
    host.places = [None, Some(vec![0])];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

/// A stage of the encode profile is handed the encoders' mask and their
/// hold under a demand as under none. No stock stage of the encode side
/// reads a hold, so a filter of the host's own build notes what it is
/// handed.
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

/// What an encode request's lists do not decide stands beside a demand as
/// without one, and is the pair's to answer: a subset hint sheds the
/// request under its name, and places or a mask of the request's own
/// decline it under the places' name. No key stays placed.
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
