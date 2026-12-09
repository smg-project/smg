//! Cases of the decode a pair or an encode request states for later: the
//! call that asks it, the answers a host takes or gives back, an
//! answer's two doors, its deadline and its session, and the prefill's
//! end it holds.

use super::*;
use crate::document::spec::Bounds;

/// A pair that asks its decode again, under a document that picks the
/// decode behind the prefill, states the later decode over a session of
/// protocol 2 or later. Its answer comes under the prefill's lease alone,
/// and the decode it names stands chosen: its send books it, and the call
/// of a host's own engine refuses it by name. A controller of protocol 1
/// may predate the word, and is asked for both sides at once.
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

/// A host's engine under the stock pair of two hash rings, whose document
/// picks a pair's decode behind its prefill. Where `by_size`, the document
/// states the pair by two bindings, in the engine of a host that keys a
/// request by its own binding: a prompt of eight token ids or more pairs
/// under the first, which names the ring's target source, and every other
/// request under the second, whose key names no target source.
fn rings_later(by_size: bool) -> InProcess {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(ring, ring).expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    if !by_size {
        return engine_of(&document);
    }
    let mut rest = document.bindings[0].clone();
    let key = rest.routing_key.as_mut().expect("the ring's key");
    key.sources.retain(|source| !source.target);
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// A pair that names its decode by its own binding states no later decode.
/// Under a document that matches by a fact of the request, a long prompt's
/// binding names a target source that both sides of its pair read: its
/// frame states the number and no later decode, so its controller issues
/// the pair whole, and no decode call leaves for it. A short prompt's
/// binding names no target source: its frame states no number, and its
/// later decode as any pair's does. Under a document that matches by the
/// model alone a frame states the number and the later decode both, as
/// before.
#[tokio::test(start_paused = true)]
async fn a_pair_that_names_its_decode_by_its_own_binding_states_no_later_decode() {
    let headers = [(target::TARGET, "1")];
    // A window of two: each of the first host's two asks is given no
    // answer, and holds its credit while it waits.
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(rings_later(true), 2, 0, &peer).paired_with_all();
    let asking = |id: &'static str, tokens: &'static [u32]| PlaceRequest {
        request_id: Some(id),
        headers: &headers,
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..again(&pair)
    };
    let sent = pair.host.frame(&mut peer, &asking(ID, &[7; 8]));
    assert_eq!((sent.named_worker, sent.decode_later), (Some(1), false));
    // Under an id of its own: the first ask's stays taken while it waits.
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

/// A host's engine whose document binds an encode request's plan and picks
/// its pair's decode behind the prefill.
fn encoding_later() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    engine_of(&document)
}

/// An encode request states its later decode as its pair does. The word
/// rides the encode frame, the answer comes under the prefill's lease
/// alone with the items' encoder beside it, and the decode it names is
/// booked at its send. Items that hold the decode to the workers that take
/// images state no later decode: such a request is asked for both sides at
/// once.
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
    // The placement said its encode out, under the prefill's lease, and
    // no word more.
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
}

/// The release of the decode side of the answer's lease under `reason`.
fn released_decode(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Decode.into(),
    })
}

/// A pair's decode call goes over the link in two halves, and takes the
/// first decode of its answer that holds. The frame names the lease, states
/// no later decode and is its first ask's otherwise. Between the halves
/// the decode stands chosen for nobody, and a second first half is refused
/// by name with nothing sent. A decode that is not ready and a target of
/// another prefill are passed over, and the decode's send names the target
/// taken.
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

/// An encode request asks its pair's decode again over the link as a pair
/// does. The call's frame names the lease and states no item, the second
/// half takes the answer's decode over the request's own three lists, and
/// the placement keeps the encoder its first answer named.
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

/// An answer's workers are found in lists too long to walk as in short
/// ones, each at its own place. An encode request's pair is found where
/// the host's classes pair one prefill with one decode, and its encoder
/// where the host's facts let one place alone hand to that prefill. Its
/// decode call's decode is found where the classes pair the sent prefill
/// with one decode more. A single request's worker is found in its list,
/// and one that left the list is passed over.
#[tokio::test(start_paused = true)]
async fn an_answers_workers_are_found_in_lists_too_long_to_walk() {
    // Three workers more than the longest list a cell walks.
    const LONG: usize = WALKED + 3;
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    // The prefill at place 18 pairs with the decodes at places 3 and 18, and
    // every other prefill with the decode at its own place. The encoder at
    // place 17 alone hands to the prefills' class.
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
    // The list as it stands now: its last worker left across the wait.
    let now = PublishedList::new(single.workers[..LONG - 1].iter().cloned().collect());
    let again = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &single.workers[17]));
    assert_eq!(placement.profile, "controller");
}

/// With no decode taken the first decision's decode stays the placement's.
/// Behind a refusal and a decision that placed nobody it stands chosen
/// again, and its send books it. Behind a frame that left with no answer
/// read, and behind a pick none of whose decodes holds, the side is given
/// up: what the pick issued is released by name, the send says nothing,
/// and a second call is refused. The pick alone says a word beside the
/// second half's answer: no target of it held.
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
    // What the call is answered, what its second half says, and whether
    // the decode stands chosen again. The last answer is a pick.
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
    }
}

/// A decode call's pick held past its side's dispatch deadline is not
/// taken, whatever its decodes hold. The side the call issued is released
/// by name, as abandoned, and given up: the first decision's decode stays,
/// its send says nothing, and a second call is refused. The deadline's
/// test stands ahead of the targets' walk: a late pick none of whose
/// decodes holds reads abandoned too. It stands behind the turn's read: a
/// late answer out of turn is given back as a failed commit and refused
/// by name. A span of zero is past at once, so the case waits for nothing.
/// The word beside the second half's answer is the deadline's for both
/// picks in turn, and none for the one out of turn.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_pick_held_past_its_deadline_is_given_up() {
    // Whether the pick's decode holds, and whether the first decision's
    // decode is sent between the halves, which puts the call out of turn.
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

/// A frame that did not leave keeps the decode chosen: a wait of zero, a
/// link no session stands on and a session that may predate the call's
/// word send nothing. An answer dropped unplaced releases by name what its
/// pick issued and leaves the side given up. A pair asked for both sides
/// at once has no decode call: its first half asks nothing and its second
/// refuses it by name.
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
    // The link's next session is welcomed on a protocol below 2.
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

/// The session that takes a decode call's frame is the one asked whether
/// its controller may predate the call's word. A session welcomed below
/// protocol 2 that takes over between the first half and its wait is sent
/// nothing: the link reads its protocol under the lock that queues the
/// frame. No lease is issued there, and the decode stands chosen. The link
/// answers any caller's frame that names a lease the same.
#[tokio::test(start_paused = true)]
async fn a_session_that_takes_over_ahead_of_the_wait_is_sent_no_decode_call() {
    use crate::service::client::{DecisionUnavailable as Unavailable, Error};

    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    // The frame is written over a session of protocol 2. The link's next
    // session is welcomed below it, ahead of the frame's queueing.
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

/// A session that ends under a decode call gives the side up, though its
/// frame never left. The link answers such an end as it answers one that
/// cut a frame's answer, behind which an issue may stand: the call cannot
/// tell the two apart.
#[tokio::test(start_paused = true)]
async fn a_session_that_ends_under_a_decode_call_gives_the_side_up() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    // The frame is written, and the session ends ahead of its queueing.
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    peer.end_session().await;
    let asked = ask.await;
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(!placement.decode_chosen(), "the side is given up");
}

/// A decode call's answer is its own placement's. Another placement
/// refuses it by name and stands as it stood. The pick the answer holds is
/// released by name, as one dropped unplaced, and its own placement's side
/// is given up.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_is_refused_by_another_placement() {
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut asking = chosen(&pair, &mut peer, &request).await;
    // Another placement of the host, under a lease of its own.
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

/// The two answers a host keeps of `pair`'s pair ([`PlacedPair`]): placed
/// by its controller's answer with its decode chosen, and its prefill
/// sent. What the request `stated` rides the decode's answer.
async fn answers_of<'a>(
    pair: &'a PairHost,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
    stated: Stated,
) -> PlacedPair {
    let placement = chosen(pair, peer, request).await;
    PlacedPair::by_engine(placement, stated).expect("a pair's two answers")
}

/// The first door of an answer a host keeps ([`Placed::decode_asked`])
/// opens for a decode that stands chosen and was not sent, and for no
/// other. An answer of the host's own pick, a decode the engine booked
/// with its prefill and a side a guard took are each answered none, and
/// their `ask` is not called.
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

    // A side a guard took: the decode went out, and its send booked it.
    let request = again(&pair);
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let sent = answers.decode.sent(answers.decode.ahead(None));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    assert!(!answers.decode.keeps_side() && unasked(&answers.decode));
    drop((sent, answers));

    // A decode the engine booked with its prefill, under a document that
    // asks no decode again.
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

/// The first door lets the side's lock go before the host waits: with its
/// future held and not awaited, the answer's send answers. That send says
/// nothing of the decode, since the call's turn stays taken.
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

/// The second door of an answer a host keeps ([`Placed::decode_placed`])
/// runs `place` between the halves, where the decode stands chosen for
/// nobody, and moves the answer as the engine's own call does: the guard
/// onto the decode the controller named, with the answer's side and what
/// the request stated. The moved decode's send books it. A second half
/// that takes the worker the guard counts answers none, with the guard as
/// it came and the side where it was.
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

/// A second door behind a send places nothing. The first decision's
/// decode went out across the wait, so a guard took the answer's side:
/// `place` is not called, the answer the host waited for falls with it,
/// and the controller hears what that answer issued released by name.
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

/// What a decode call's answer issued is given back by name where the
/// call cannot take it. An answer that cannot be read as a decode call's
/// gives back the decode side alone, as late, and the side is given up. A
/// pick that meets a prefill ended between the halves, or a decode sent
/// between them, is refused by the name the call in process is refused
/// by, and released. A send between the halves says nothing and ends the
/// call, and the decode's own end behind it says nothing.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_that_cannot_be_taken_is_given_back() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    // Both sides' leases are no answer of a decode call.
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

/// The call of a pair's decode side stands in the same two halves, and the
/// order of that side's own call holds across them: a prefill's end that
/// waits for the decode side's word is said behind the decode the call
/// took. The prefill side has no decode call. The side's second half says
/// the word beside its answer as the placement's does: a pick none of
/// whose decodes holds is given up through it.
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

/// A decode call says a word beside its second half's answer of a pick it
/// gave back in its turn, and of no other answer. A decode taken, a frame
/// that did not leave, the controller's refusal, a decision that placed
/// nobody, an answer that was lost and a placement the host's own engine
/// made each say none. So does a call refused by name that held a pick:
/// the decode's send between the halves put it out of turn, what the pick
/// issued is given back, and the refusal names why.
#[tokio::test(start_paused = true)]
async fn every_other_answer_of_a_decode_call_says_no_word() {
    let busy = || Answer::Busy(proto::Busy::default());
    let queue = || {
        Answer::Decision(proto::Decision {
            outcome: Some(Told::Queue(proto::Queue::default())),
            ..proto::Decision::default()
        })
    };
    // Each road, what its second half answers, and whether the decode
    // stands chosen behind it: three roads answer one value, and that
    // word holds each to its own branch. A road that is told no answer
    // waits its ask out.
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

/// The sides of a pair placed behind a later decode keep the order of its
/// words over a link, for a host that keeps no whole placement. A prefill's
/// end said ahead of the decode's send waits for that send: the decode is
/// booked at it, and the prefill's end follows it.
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

/// A decode side its call gave up keeps the order of its pair, and holds
/// its prefill's end no longer than a chosen decode does. A prefill's end
/// said ahead of the decode's send waits for that send, which says nothing
/// of the decode. One said behind that send is said when it comes, behind
/// a call that took no decode and behind an answer dropped unplaced.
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
