use super::*;
use crate::document::spec::Bounds;

/// Protocol 1 may predate deferred decode, so ask for both sides together below protocol 2.
#[tokio::test(start_paused = true)]
async fn a_pair_states_its_later_decode_and_books_it_at_its_send() {
    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    assert!(sent.decode_later, "the frame states the later decode");
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    assert!(placement.decode_chosen());
    let refused = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(placement.decode_again(&request), Err(refused));
    assert!(silent(&mut peer), "nothing is booked for the decode yet");

    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let mut said = Vec::new();
    for _ in 0..4 {
        said.push(match report(&mut peer).await {
            Frame::Dispatched(sent) => ("sent", sent.side, u64::from(sent.target_index)),
            Frame::Completed(end) => ("ended", end.side, end.served),
            other => panic!("a word of neither kind: {other:?}"),
        });
    }
    let (first, second) = (proto::Side::Prefill.into(), proto::Side::Decode.into());
    let (prefill, decode) = pair.rows(1);
    let heard = [
        ("sent", first, 0),
        ("sent", second, 0),
        ("ended", second, decode.0),
        ("ended", first, prefill.0),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));

    let mut old = Peer::speaking(1, 1);
    old.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &old);
    let sent = pair.host.frame(&mut old, &again(&pair));
    assert!(!sent.decode_later, "protocol 1 may predate the word");
}

fn rings_later(by_size: bool) -> InProcess {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(ring, ring).expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    if !by_size {
        return engine_of(&document);
    }
    let rest = document.bindings[0].clone();
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

#[tokio::test(start_paused = true)]
async fn a_pair_that_names_its_decode_beside_a_request_match_states_no_later_decode() {
    let headers = [(target::TARGET, "1")];
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(rings_later(true), 2, 0, &peer).paired_with_all();
    let asking = |id: &'static str, tokens: &'static [u32]| PlaceRequest {
        request_id: Some(id),
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..again(&pair)
    };
    let named = PlaceRequest {
        headers: &headers,
        ..asking(ID, &[7; 8])
    };
    let sent = pair.host.frame(&mut peer, &named);
    assert_eq!((sent.named_worker, sent.decode_later), (Some(1), false));
    let sent = pair.host.frame(&mut peer, &asking("\u{2}", &[7; 7]));
    assert_eq!((sent.named_worker, sent.decode_later), (None, true));

    let mut alone = Peer::speaking(1, 2);
    alone.read_hello().await;
    let pair = PairHost::of(rings_later(false), 2, 0, &alone).paired_with_all();
    let request = PlaceRequest {
        headers: &headers,
        ..again(&pair)
    };
    let sent = pair.host.frame(&mut alone, &request);
    assert_eq!((sent.named_worker, sent.decode_later), (Some(1), true));
}

fn encoding_later() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    engine_of(&document)
}

#[tokio::test(start_paused = true)]
async fn an_encode_request_states_its_later_decode_as_its_pair_does() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(encoding_later(), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = |id, items| PlaceRequest {
        request_id: Some(id),
        decode_again: true,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let request = stated(ID, items);
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(0).0], false));
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    assert!(
        sent.decode_later,
        "the encode frame states the later decode"
    );
    assert!(sent.encode.is_some(), "an encode request's frame");
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    let Frame::Dispatched(out) = report(&mut peer).await else {
        panic!("the encode side's dispatch");
    };
    let encode = i32::from(proto::Side::Encode);
    assert_eq!((out.lease_id, out.side), (LEASE, encode));
    assert!(silent(&mut peer), "nothing is booked for the decode yet");

    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let mut said = Vec::new();
    for _ in 0..4 {
        said.push(match report(&mut peer).await {
            Frame::Dispatched(sent) => ("sent", sent.side),
            Frame::Completed(end) => ("ended", end.side),
            other => panic!("a word of neither kind: {other:?}"),
        });
    }
    let (first, second) = (proto::Side::Prefill.into(), proto::Side::Decode.into());
    let heard = [
        ("sent", first),
        ("sent", second),
        ("ended", second),
        ("ended", first),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));

    let images = EncodeItems {
        decode_images: true,
        ..items
    };
    let sent = host.frame(&mut peer, &stated("\u{2}", images));
    assert!(sent.encode.is_some(), "an encode request's frame");
    assert!(
        !sent.decode_later,
        "a decode held to images is asked with its prefill"
    );

    let ring = "consistent_hashing";
    let mut matched = PolicySpec::epd_presets("round_robin", ring, ring).expect("the presets");
    matched.generation = 1;
    matched.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let rest = matched.bindings[0].clone();
    matched.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    matched.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&matched, &catalog, &[]).expect("validates");
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(InProcess::new(applied), 2, 2, &peer);
    let three = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let headers = [(target::TARGET, "1")];
    let named = PlaceRequest {
        request_id: Some("\u{3}"),
        headers: &headers,
        decode_again: true,
        encode: Some(items),
        prompt: Prompt {
            tokens: Some(&[7; 8]),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let sent = pair.host.frame(&mut peer, &named);
    assert_eq!(
        (sent.named_worker, sent.encode.is_some(), sent.decode_later),
        (Some(1), true, false)
    );
}

fn released_decode(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Decode.into(),
    })
}

#[tokio::test(start_paused = true)]
async fn a_pairs_decode_call_takes_the_first_decode_that_holds() {
    fn crosses_threads<T: Send>(value: T) -> T {
        value
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;

    let ask = crosses_threads(placement.decode_asked(&host.objects, &request, WAIT));
    assert!(!placement.decode_chosen(), "the call is out");
    let (prefill, other) = (pair.rows(0).0, pair.rows(1).0);
    let (first, second) = (pair.rows(1).1, pair.rows(2).1);
    let picked = [(prefill, second), (other, first), (prefill, first)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    trip(pair.workers(2).1);
    let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
    assert_eq!((sent.decode_of, sent.decode_later), (Some(LEASE), false));
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Prefill)));
    let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
    let refused = out_of_turn(DecodeRefused::DecodeStands);
    assert_eq!(placement.decode_placed(twice, &request), Err(refused));
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );

    let asked = crosses_threads(asked);
    placement.decode_placed(asked, &request).expect("a decode");
    let taken = pair.workers(1).1;
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, taken) && !placement.decode_chosen());
    assert_eq!(placement.decode_id(), Some(worker_id(taken.as_ref())));
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!(
        (sent.lease_id, sent.side, sent.target_index),
        (LEASE, side, 2)
    );
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the decode's end");
    };
    assert_eq!((end.side, end.served), (side, first.0));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_encode_requests_decode_call_states_no_item() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(encoding_later(), 2, 2, &peer).paired_with_all();
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        request_id: Some(ID),
        decode_again: true,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(0).0], false));
    let (_, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(placement.decode_chosen());
    let Frame::Dispatched(out) = report(&mut peer).await else {
        panic!("the encode side's dispatch");
    };
    assert_eq!(out.side, i32::from(proto::Side::Encode));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
    assert_eq!((sent.decode_of, sent.decode_later), (Some(LEASE), false));
    assert!(sent.encode.is_none(), "a decode call states no item");
    placement.decode_placed(asked, &request).expect("a decode");
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, pair.workers(1).1));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!((sent.lease_id, sent.side), (LEASE, side));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_answers_workers_are_found_in_lists_too_long_to_walk() {
    const LONG: usize = WALKED + 3;
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    // Only encoder 17 can hand off to class 1. Prefill 18 also accepts decode 3.
    let mut pair = PairHost::of(encoding_later(), LONG, LONG, &peer);
    let partners = |place: u32| match place {
        18 => vec![3, 18],
        own => vec![own],
    };
    let partners: Vec<Vec<u32>> = (0..).take(LONG).map(partners).collect();
    pair.classes = PartnerClasses::number(LONG, partners.iter().map(|own| &own[..]));
    let mut facts = [EncoderFacts { class: 2, ..HANDS }; LONG];
    facts[17] = HANDS;
    let host = &pair.host;
    let three = EncodeLists::of(pair.lists(&Open), pair.encoders.lent(), &facts, &[1; LONG]);
    let keys = [Identity::NONE];
    let request = PlaceRequest {
        request_id: Some(ID),
        decode_again: true,
        encode: Some(EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        }),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_under(&[pair.rows(18)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(17).0], false));
    let (_, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(18);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode) && placement.decode_chosen());
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(17).1));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(18).0, pair.rows(3).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.decode_placed(asked, &request).expect("a decode");
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, pair.workers(3).1));
    drop(placement);

    let single = Host::new(LONG, &peer);
    let first = PlaceRequest {
        request_id: Some("\u{2}"),
        ..single.request()
    };
    let told = pick_of(&[single.rows[LONG - 1], single.rows[17]]);
    let (_, asked) = single.asked(&mut peer, &first, told).await;
    let now = PublishedList::new(single.workers[..LONG - 1].iter().cloned().collect());
    let again = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &single.workers[17]));
    assert_eq!(placement.profile, "controller");
}

#[tokio::test(start_paused = true)]
async fn a_decode_call_that_takes_no_decode_leaves_the_first_decisions() {
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    let shed = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let saturated = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "controller",
        retry_after_secs: 3,
        side: None,
    };
    let busy = Answer::Busy(proto::Busy::default());
    let cases = [
        (Some(busy), Unplaced::NoWorkers, true),
        (Some(shed), saturated, true),
        (None, Unplaced::NoWorkers, false),
        (None, Unplaced::NoWorkers, false),
    ];
    for (at, (told, unplaced, stands)) in cases.into_iter().enumerate() {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let picks = at == 3;
        let told = told.or_else(|| {
            let other = (pair.rows(0).0, pair.rows(1).1);
            picks.then(|| pairs_under(&[other], &[proto::Side::Decode]))
        });
        let asked = match told {
            Some(told) => host.answered(&mut peer, ask, told, None).await.1,
            None => {
                let late = timeout(PATIENCE, ask).await.expect("the wait ends the ask");
                assert!(poll(pin!(peer.requests.next())).is_ready(), "it was sent");
                late
            }
        };
        if picks {
            trip(pair.workers(1).1);
        }
        let word = picks.then_some(GivenUp::NoTargetHeld);
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (Err(unplaced), word), "{at}");
        if picks {
            let given_back = released_decode(Reason::CommitFailed);
            assert_eq!(report(&mut peer).await, given_back);
        }
        assert_eq!(placement.decode_chosen(), stands, "{at}");
        let kept = placement.decode.as_ref().expect("a pair's decode");
        assert!(Arc::ptr_eq(kept, pair.workers(0).1), "{at}");
        if !stands {
            let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
            let refused = out_of_turn(DecodeRefused::DecodeStands);
            assert_eq!(placement.decode_placed(twice, &request), Err(refused));
        }
        placement.sent(Side::Decode);
        if stands {
            let Frame::Dispatched(sent) = report(&mut peer).await else {
                panic!("the decode's dispatch");
            };
            let side = i32::from(proto::Side::Decode);
            assert_eq!((sent.side, sent.target_index), (side, 0), "{at}");
        }
        assert!(silent(&mut peer), "{at}");
        let mut page = String::new();
        host.engine.render_series(&mut page);
        let family = "smg_policy_placed_without_controller_total";
        assert!(!page.contains(family), "{at}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_decode_calls_pick_held_past_its_deadline_is_given_up() {
    let rounds = [(true, false), (false, false), (true, true)];
    for (at, (holds, sent_between)) in rounds.into_iter().enumerate() {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let other = (pair.rows(0).0, pair.rows(1).1);
        let late = spanning(pairs_under(&[other], &[proto::Side::Decode]), 0);
        let (_, asked) = host.answered(&mut peer, ask, late, None).await;
        if !holds {
            trip(pair.workers(1).1);
        }
        if sent_between {
            placement.sent(Side::Decode);
            assert!(silent(&mut peer), "a send between the halves is silent");
        }
        let (unplaced, reason, word) = if sent_between {
            let stands = out_of_turn(DecodeRefused::DecodeStands);
            (stands, Reason::CommitFailed, None)
        } else {
            let late = Some(GivenUp::PastDeadline);
            (Unplaced::NoWorkers, Reason::Abandoned, late)
        };
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (Err(unplaced), word), "{at}");
        assert_eq!(report(&mut peer).await, released_decode(reason), "{at}");
        assert!(!placement.decode_chosen(), "{at}");
        let kept = placement.decode.as_ref().expect("a pair's decode");
        assert!(Arc::ptr_eq(kept, pair.workers(0).1), "{at}");
        if !sent_between {
            let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
            let refused = out_of_turn(DecodeRefused::DecodeStands);
            assert_eq!(placement.decode_placed(twice, &request), Err(refused));
            placement.sent(Side::Decode);
        }
        assert!(silent(&mut peer), "{at}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_decode_call_that_does_not_leave_keeps_the_decode_chosen() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let no_wait = placement.decode_asked(&host.objects, &request, Duration::ZERO);
    let no_wait = no_wait.await;
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(no_wait, &request), untaken);
    assert!(placement.decode_chosen(), "no frame left");

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    assert!(!placement.decode_chosen(), "the side is given up");
    placement.sent(Side::Decode);
    assert!(silent(&mut peer), "a side given up says nothing");

    let mut away = Peer::speaking(1, 2);
    away.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &away).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut away, &request).await;
    away.end_session().await;
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "no session took a frame");

    let mut older = Peer::speaking(1, 2);
    older.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &older).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut older, &request).await;
    drop(older.redial(1));
    older.read_hello().await;
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert!(
        poll(pin!(older.requests.next())).is_pending(),
        "nothing sent"
    );
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "the word may be unread there");

    let mut whole = Peer::new(1);
    whole.read_hello().await;
    let pair = PairHost::new(2, &whole);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked_beside(&mut whole, &request, told, None).await;
    let mut placement = asked.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert!(
        poll(pin!(whole.requests.next())).is_pending(),
        "nothing sent"
    );
    let refused = out_of_turn(DecodeRefused::NotChosen);
    assert_eq!(placement.decode_placed(asked, &request), Err(refused));
}

#[tokio::test(start_paused = true)]
async fn a_session_that_takes_over_ahead_of_the_wait_is_sent_no_decode_call() {
    use crate::service::client::{DecisionUnavailable as Unavailable, Error};

    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    // Build under protocol 2, then switch to protocol 1 before queueing.
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    drop(peer.redial(1));
    peer.read_hello().await;
    let asked = ask.await;
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "the frame did not leave");

    let named = proto::DecideRequest {
        decode_of: Some(LEASE),
        ..host.frame(&mut peer, &request)
    };
    let refused = host.link.ask(named, WAIT).await;
    assert!(
        matches!(
            refused,
            Err(Unavailable::Unsent(Error::OutOfRange("decode_of")))
        ),
        "{refused:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_session_that_ends_under_a_decode_call_gives_the_side_up() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    peer.end_session().await;
    let asked = ask.await;
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(!placement.decode_chosen(), "the side is given up");
}

#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_is_refused_by_another_placement() {
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut asking = chosen(&pair, &mut peer, &request).await;
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let Answer::Decision(mut told) = told else {
        panic!("a pick is a decision");
    };
    told.leases[0].id = LEASE + 1;
    let told = Answer::Decision(told);
    let (_, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    let mut other = asked.place(&request).expect("a placement");
    other.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = asking.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let refused = out_of_turn(DecodeRefused::NoLease);
    let said = other.decode_placed_saying(asked, &request);
    assert_eq!(said, (Err(refused), None), "a refusal by name says no word");
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    assert!(other.decode_chosen(), "it stands as it stood");
    assert!(!asking.decode_chosen(), "its own side is given up");
    assert!(silent(&mut peer));
}

async fn answers_of<'a>(
    pair: &'a PairHost,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
    stated: Stated,
) -> PlacedPair {
    let placement = chosen(pair, peer, request).await;
    PlacedPair::by_engine(placement, stated).expect("a pair's two answers")
}

#[tokio::test(start_paused = true)]
async fn an_answers_first_door_opens_for_a_decode_owed_a_call_alone() {
    fn unasked(answer: &Placed) -> bool {
        let ask = |_: &PlacementSide, _: Stated| panic!("no call is owed");
        answer.decode_asked(ask).is_none()
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let own = Placed::from(Arc::clone(pair.workers(0).1));
    assert!(unasked(&own), "an answer of the host's own pick");

    let request = again(&pair);
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let sent = answers.decode.sent(answers.decode.ahead(None));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    assert!(!answers.decode.keeps_side() && unasked(&answers.decode));
    drop((sent, answers));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = pair.host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    assert!(answers.decode.keeps_side() && unasked(&answers.decode));
}

#[tokio::test(start_paused = true)]
async fn an_answers_first_door_holds_no_lock_across_the_wait() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT))
        .expect("a call is owed");
    let sent = answers.decode.sent(answers.decode.ahead(None));
    assert!(sent.counts(pair.workers(0).1) && !answers.decode.keeps_side());
    assert!(
        silent(&mut peer),
        "a send behind the first half says nothing"
    );
    drop(ask);
    assert!(
        silent(&mut peer),
        "a future that was not awaited sent no frame"
    );
}

#[tokio::test(start_paused = true)]
async fn an_answers_second_door_places_between_the_halves_and_moves_the_answer() {
    let stated = Stated::of_limit(Some(7));
    for moves in [true, false] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let answers = answers_of(&pair, &mut peer, &request, stated).await;
        let ahead = answers.decode.ahead(None);
        let ask = answers.decode.decode_asked(|side, kept| {
            assert_eq!(kept, stated, "{moves}");
            side.decode_asked(&host.objects, &request, WAIT)
        });
        let ask = ask.expect("a call is owed");
        let named = if moves { 1 } else { 0 };
        let picked = [(pair.rows(0).0, pair.rows(named).1)];
        let told = pairs_under(&picked, &[proto::Side::Decode]);
        let (_, asked) = host.answered(&mut peer, ask, told, None).await;
        let (moved, guard) = answers.decode.decode_placed(ahead, |side, kept, _| {
            assert!(!side.decode_chosen(), "the call is out: {moves}");
            assert_eq!(kept, stated, "{moves}");
            side.decode_placed(asked, &request).ok()
        });
        let taken = pair.workers(named).1;
        assert!(guard.counts(taken), "{moves}");
        assert_eq!(moved.is_some(), moves);
        let answer = moved.as_ref().unwrap_or(&answers.decode);
        assert!(Arc::ptr_eq(answer.worker(), taken) && answer.keeps_side());
        assert_eq!(answer.stated(), stated, "what the request stated is kept");
        assert_eq!(
            answers.decode.keeps_side(),
            !moves,
            "the side moved with it"
        );
        let sent = answer.sent(guard);
        let Frame::Dispatched(said) = report(&mut peer).await else {
            panic!("the decode's dispatch: {moves}");
        };
        let side = i32::from(proto::Side::Decode);
        assert_eq!((said.lease_id, said.side), (LEASE, side), "{moves}");
        assert!(sent.counts(taken) && !answer.keeps_side(), "{moves}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_answers_second_door_behind_a_send_releases_what_was_issued() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT))
        .expect("a call is owed");
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let sent = answers.decode.sent(answers.decode.ahead(None));
    assert!(
        silent(&mut peer),
        "a send behind the first half says nothing"
    );

    let place = move |_: &mut PlacementSide, _: Stated, _: &WorkerLoadGuard| {
        drop(asked);
        panic!("no side to place on")
    };
    let (moved, sent) = answers.decode.decode_placed(sent, place);
    assert!(moved.is_none() && sent.counts(pair.workers(0).1));
    let given_back = released_decode(Reason::Abandoned);
    assert_eq!(report(&mut peer).await, given_back, "the answer fell");
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_that_cannot_be_taken_is_given_back() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let late = released_decode(Reason::LateDecision);
    assert_eq!(report(&mut peer).await, late);
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(!placement.decode_chosen() && silent(&mut peer));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("the prefill's end");
    };
    let gone = out_of_turn(DecodeRefused::NoLease);
    assert_eq!(placement.decode_placed(asked, &request), Err(gone));
    let given_back = released_decode(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_back);
    assert!(silent(&mut peer));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.sent(Side::Decode);
    assert!(silent(&mut peer), "a send between the halves says nothing");
    let sent = out_of_turn(DecodeRefused::DecodeStands);
    assert_eq!(placement.decode_placed(asked, &request), Err(sent));
    assert_eq!(report(&mut peer).await, given_back);
    assert!(!placement.decode_chosen() && silent(&mut peer));
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert!(
        silent(&mut peer),
        "the side owes nothing: its end says nothing"
    );
}

#[tokio::test(start_paused = true)]
async fn a_pairs_decode_side_asks_its_decode_in_two_halves() {
    fn crosses_threads<T: Send>(value: T) -> T {
        value
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    assert!(decode.decode_chosen());

    let asked = prefill.decode_asked(&host.objects, &request, WAIT).await;
    let refused = out_of_turn(DecodeRefused::NotChosen);
    assert_eq!(prefill.decode_placed(asked, &request).err(), Some(refused));
    let ended = Outcome::reported(200, TransportClass::Ok);
    prefill.side_end().reported(ended);
    drop(prefill);
    assert!(silent(&mut peer), "the prefill's end waits for the decode");

    let ask = crosses_threads(decode.decode_asked(&host.objects, &request, WAIT));
    assert!(!decode.decode_chosen(), "the call is out");
    let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    assert!(
        silent(&mut peer),
        "the prefill's end waits across the halves"
    );
    let taken = decode.decode_placed(asked, &request).expect("a decode");
    assert!(Arc::ptr_eq(&taken, pair.workers(1).1));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind the decode the call took");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    decode.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!((sent.side, sent.target_index), (side, 0));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (_prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    trip(pair.workers(1).1);
    let (untaken, word) = decode.decode_placed_saying(asked, &request);
    assert_eq!(untaken.err(), Some(Unplaced::NoWorkers));
    assert_eq!(word, Some(GivenUp::NoTargetHeld), "through the side's form");
    let given_back = released_decode(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_back);
}

#[tokio::test(start_paused = true)]
async fn every_other_answer_of_a_decode_call_says_no_word() {
    let busy = || Answer::Busy(proto::Busy::default());
    let queue = || {
        Answer::Decision(proto::Decision {
            outcome: Some(Told::Queue(proto::Queue::default())),
            ..proto::Decision::default()
        })
    };
    let roads = [
        ("a decode taken", Ok(()), false),
        ("no frame left", Err(Unplaced::NoWorkers), true),
        ("the controller's refusal", Err(Unplaced::NoWorkers), true),
        ("a decision that placed nobody", Err(Unplaced::Queued), true),
        ("an answer lost", Err(Unplaced::NoWorkers), false),
        (
            "out of turn with a pick",
            Err(out_of_turn(DecodeRefused::DecodeStands)),
            false,
        ),
        ("the host's own engine", Ok(()), false),
    ];
    for (road, answer, chosen_behind) in roads {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = if road == "the host's own engine" {
            let (_, asked) = host.asked(&mut peer, &request, busy()).await;
            let mut own = asked.place(&request).expect("the host's own placement");
            own.sent(Side::Prefill);
            own
        } else {
            chosen(&pair, &mut peer, &request).await
        };
        let wait = if road == "no frame left" {
            Duration::ZERO
        } else {
            WAIT
        };
        let ask = placement.decode_asked(&host.objects, &request, wait);
        let picked = [(pair.rows(0).0, pair.rows(1).1)];
        let told = match road {
            "a decode taken" | "out of turn with a pick" => {
                Some(pairs_under(&picked, &[proto::Side::Decode]))
            }
            "the controller's refusal" => Some(busy()),
            "a decision that placed nobody" => Some(queue()),
            _ => None,
        };
        let asked = match told {
            Some(told) => host.answered(&mut peer, ask, told, None).await.1,
            None => timeout(PATIENCE, ask).await.expect("the ask ends"),
        };
        if road == "out of turn with a pick" {
            placement.sent(Side::Decode);
        }
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (answer, None), "{road}");
        assert_eq!(placement.decode_chosen(), chosen_behind, "{road}");
        if road == "out of turn with a pick" {
            let given_back = released_decode(Reason::CommitFailed);
            assert_eq!(report(&mut peer).await, given_back, "{road}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_sides_of_a_later_decode_hold_the_prefills_end_for_the_decodes_send() {
    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let (_, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    let placement = asked.place(&request).expect("a placement");
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    prefill.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the prefill's send");
    };
    assert_eq!(sent.side, i32::from(proto::Side::Prefill));
    prefill
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(prefill);
    assert!(
        silent(&mut peer),
        "the prefill's end waits for the decode's send"
    );
    decode.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's send");
    };
    assert_eq!(sent.side, i32::from(proto::Side::Decode));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind the decode's send");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    decode
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(decode);
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the decode's end");
    };
    assert_eq!(end.side, i32::from(proto::Side::Decode));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_side_its_call_gave_up_holds_its_prefills_end_to_its_send_alone() {
    for sent_first in [false, true] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let placement = chosen(&pair, &mut peer, &request).await;
        let (prefill, decode) = placement.kept().sides();
        let mut decode = decode.expect("a pair's decode side");
        let ask = decode.decode_asked(&host.objects, &request, WAIT);
        let late = timeout(PATIENCE, ask).await.expect("the wait ends the ask");
        let untaken = Some(Unplaced::NoWorkers);
        assert_eq!(decode.decode_placed(late, &request).err(), untaken);
        assert!(!decode.decode_chosen(), "the side is given up");
        if sent_first {
            decode.sent();
            assert!(silent(&mut peer), "a side given up says nothing");
        }
        let ended = Outcome::reported(200, TransportClass::Ok);
        prefill.side_end().reported(ended);
        drop(prefill);
        if !sent_first {
            assert!(silent(&mut peer), "the prefill's end waits for the send");
            decode.sent();
        }
        let Frame::Completed(end) = report(&mut peer).await else {
            panic!("the prefill's end: {sent_first}");
        };
        assert_eq!(end.side, i32::from(proto::Side::Prefill));
        assert!(silent(&mut peer), "a side given up says nothing");
    }

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    decode.sent();
    assert!(silent(&mut peer), "a side given up says nothing");
    prefill
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(prefill);
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind an answer dropped and a send");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_deferred_decode_answered_after_reconnect_dispatches_on_the_new_session() {
    use crate::tracking::SessionGone;

    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let old_session = peer.link.session().expect("initial session");
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    drop(peer.redial_speaking(2, 2));
    peer.read_hello().await;
    let new_session = peer.link.session().expect("reconnected session");
    assert_ne!(new_session, old_session);

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement
        .decode_placed(asked, &request)
        .expect("deferred decode placed on new session");

    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let ahead = answers.decode.ahead(None);
    let ahead = match answers.decode.try_sent_on_session(ahead, old_session) {
        Err((guard, gone)) => {
            assert_eq!(gone, SessionGone::Changed);
            guard
        }
        Ok(_) => panic!("prefill session must not dispatch a reconnected decode"),
    };
    assert!(silent(&mut peer), "no dispatch queued on stale session");
    let Ok(_guard) = answers.decode.try_sent_on_session(ahead, new_session) else {
        panic!("reconnected answering session must dispatch deferred decode");
    };
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched frame for deferred decode");
    };
    assert_eq!(sent.side, i32::from(proto::Side::Decode));
}

#[tokio::test(start_paused = true)]
async fn a_decode_call_still_refuses_a_decode_with_no_room() {
    #[derive(Debug)]
    struct WaitingFullDecode;

    impl PairAdmission for WaitingFullDecode {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, decode: usize) -> bool {
            decode != 1
        }

        fn waits_for_room(&self, _: usize, _: usize) -> bool {
            true
        }
    }

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let host = &pair.host;
    let initial = again(&pair);
    let mut placement = chosen(&pair, &mut peer, &initial).await;

    let request = PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, pair.lists(&WaitingFullDecode))
    };
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let (untaken, word) = placement.decode_placed_saying(asked, &request);
    assert_eq!(untaken.err(), Some(Unplaced::NoWorkers));
    assert_eq!(word, Some(GivenUp::NoTargetHeld));
    assert_eq!(
        report(&mut peer).await,
        released_decode(Reason::CommitFailed)
    );
    assert!(silent(&mut peer));
}
