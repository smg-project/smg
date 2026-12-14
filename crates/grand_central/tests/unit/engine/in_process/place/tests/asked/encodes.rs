//! Cases of an encode request under a controller: the encoders its answer
//! names, its encode out, an encoder that does not hold, a column of
//! another length, and a request that names its worker.

use super::*;

/// An encode request's items go to the encoders the answer names beside
/// its pair, in the keys' order, each the host's own object in its encoder
/// list. The frame is the pair's one ask: it states the items, at the
/// encode phase. An answer by chunks names fewer encoders than keys, and
/// each takes a chunk of the items ([`EncodePlaced::runs`]): the host says
/// its encoders hand a prepared input on. Items that are references go as
/// one to an encoder the host says pushes and processes references itself.
/// Three lists with no item stated are asked as their pair, and their
/// placement names no encoder.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_items_go_to_the_encoders_the_answer_names() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = |id, lists, encode| PlaceRequest {
        request_id: Some(id),
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let (told, beside) = (
        pairs_of(&[pair.rows(1)]),
        Some(placed_on(&[pair.encoder(1).0, pair.encoder(0).0], false)),
    );
    let with_items = stated(ID, three, Some(items));
    let (sent, asked) = host
        .asked_beside(&mut peer, &with_items, told, beside)
        .await;
    let said = sent
        .encode
        .map(|said| (said.keys.len(), said.one.is_some()));
    assert_eq!(said, Some((2, false)));
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Encode)));
    let placement = asked.place(&with_items).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 2);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(1).1));
    assert!(Arc::ptr_eq(&encoders[1], pair.encoder(0).1));
    assert!(!placement.encoders.one() && placement.owes_events());
    drop(placement);

    // An answer by chunks: one encoder that hands a prepared input on takes
    // both items, and not as one.
    let prepared = EncoderFacts {
        handoff: EncodeHandoff::PreparedInput,
        ..HANDS
    };
    let handing = [prepared; 2];
    let by_chunks = EncodeLists::of(lists, pair.encoders.lent(), &handing, &[1, 1]);
    let chunked = stated("\u{4}", by_chunks, Some(items));
    let (told, beside) = (
        pairs_of(&[pair.rows(0)]),
        Some(placed_on(&[pair.encoder(0).0], false)),
    );
    let (_, asked) = host.asked_beside(&mut peer, &chunked, told, beside).await;
    let placement = asked.place(&chunked).expect("a placement");
    let encoders = placement.encoders.workers();
    assert_eq!((encoders.len(), placement.encoders.one()), (1, false));
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    drop(placement);

    // References taken as one, on an encoder that pushes and processes them.
    let pushing = EncoderFacts {
        handoff: EncodeHandoff::Push,
        references: true,
        ..HANDS
    };
    let facts = [HANDS, pushing];
    let pushed = EncodeLists::of(lists, pair.encoders.lent(), &facts, &[1, 1]);
    let as_one = EncodeItems {
        one: Some(Identity::NONE),
        references: true,
        ..items
    };
    let with_one = stated("\u{2}", pushed, Some(as_one));
    let (told, beside) = (
        pairs_of(&[pair.rows(0)]),
        Some(placed_on(&[pair.encoder(1).0], true)),
    );
    let (sent, asked) = host.asked_beside(&mut peer, &with_one, told, beside).await;
    let said = sent
        .encode
        .map(|said| (said.one.is_some(), said.references));
    assert_eq!(said, Some((true, true)));
    let placement = asked.place(&with_one).expect("a placement");
    let encoders = placement.encoders.workers();
    assert_eq!((encoders.len(), placement.encoders.one()), (1, true));
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(1).1));
    drop(placement);

    let no_item = stated("\u{3}", three, None);
    let told = pairs_of(&[pair.rows(0)]);
    let (sent, asked) = host.asked_beside(&mut peer, &no_item, told, None).await;
    assert!(sent.encode.is_none(), "a pair's frame");
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Prefill)));
    let placement = asked.place(&no_item).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(0).0));
    assert!(placement.encoders.workers().is_empty());
}

/// An encode request placed by its controller's answer says the
/// controller the encode side's dispatch where the answer is taken: once,
/// under the pair's lease and the index of the target taken, and ahead of
/// every word of the pair. Its items go out from there, and the
/// controller's file keeps the pair's lease while the encode runs. The
/// handle owes what it owed: the prefill's send is the next word, and a
/// placement let go unsent says the pair's release. Three lists with no
/// item stated say no such word, and neither does a pair's request: the
/// prefill's send is the first word of each.
#[tokio::test(start_paused = true)]
async fn an_encode_request_placed_by_its_answer_says_its_encode_out() {
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let side_of = |frame: Frame| {
        let Frame::Dispatched(said) = frame else {
            panic!("a dispatch: {frame:?}");
        };
        let side = proto::Side::try_from(said.side).expect("a side");
        (said.lease_id, said.target_index, side)
    };

    // Sent: the encode's word, then the prefill's own. The pick's second
    // target is the one that holds: its first names a decode's row for its
    // prefill.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let request = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let off = (pair.rows(0).1, pair.rows(0).1);
    let told = pairs_of(&[off, pair.rows(1)]);
    let beside = Some(placed_on(&[pair.encoder(1).0, pair.encoder(0).0], false));
    let asked = pair.host.asked_beside(&mut peer, &request, told, beside);
    let (_, asked) = asked.await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(1).0));
    let out = side_of(report(&mut peer).await);
    assert_eq!(out, (LEASE, 1, proto::Side::Encode));
    assert!(silent(&mut peer), "said once, and no word of the pair yet");
    placement.sent(Side::Prefill);
    let sent = side_of(report(&mut peer).await);
    assert_eq!(sent, (LEASE, 1, proto::Side::Prefill));
    drop(placement);

    // Let go unsent: the encode's word, then the pair's release. The
    // handle still owed the prefill's dispatch.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let request = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_of(&[pair.rows(0)]);
    let beside = Some(placed_on(&[pair.encoder(0).0, pair.encoder(1).0], false));
    let asked = pair.host.asked_beside(&mut peer, &request, told, beside);
    let (_, asked) = asked.await;
    let placement = asked.place(&request).expect("a placement");
    let out = side_of(report(&mut peer).await);
    assert_eq!(out, (LEASE, 0, proto::Side::Encode));
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    // Three lists with no item stated, and a pair's two: no encode goes
    // out, and the prefill's send is the first word.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let no_item = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let two = PairHost::request("\u{2}", lists);
    for request in [no_item, two] {
        let told = pairs_of(&[pair.rows(0)]);
        let asked = pair.host.asked_beside(&mut peer, &request, told, None);
        let (_, asked) = asked.await;
        let mut placement = asked.place(&request).expect("a placement");
        assert!(placement.encoders.workers().is_empty());
        placement.sent(Side::Prefill);
        let sent = side_of(report(&mut peer).await);
        assert_eq!(sent, (LEASE, 0, proto::Side::Prefill));
        placement.sent(Side::Decode);
        let sent = side_of(report(&mut peer).await);
        assert_eq!(sent, (LEASE, 0, proto::Side::Decode));
        let ok = || Outcome::reported(200, TransportClass::Ok);
        placement.ended(Side::Prefill, ok());
        placement.ended(Side::Decode, ok());
        for _ in 0..2 {
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        }
    }
}

/// Behind an encoder that does not hold no target is taken: the answer is
/// given up whole and the host's engine decides. What the host states
/// beside its encoders crosses in no frame, and is read of the encoders
/// the answer names: one outside the places the request may take, one a
/// veto of the host masks, one of another class than the pair's prefill,
/// one that states no end, one outside the encoder list, one that does not
/// process the references of items that are references, one that does not
/// push for items placed as one, and one that is not ready hold for
/// nothing. Neither does an answer of fewer encoders than keys whose
/// encoder hands no prepared input on.
#[tokio::test(start_paused = true)]
async fn behind_an_encoder_that_does_not_hold_no_target_is_taken() {
    let mut peer = Peer::new(9);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (first, second) = (pair.encoder(0).0, pair.encoder(1).0);
    let both = Some(placed_on(&[first, second], false));
    let open = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let other_class = EncoderFacts { class: 2, ..HANDS };
    let no_end = EncoderFacts { class: 0, ..HANDS };
    let references = EncodeItems {
        references: true,
        ..items
    };
    let as_one = EncodeItems {
        one: Some(Identity::NONE),
        ..items
    };
    // Each ask, under an id of its own: the lists as the host states them,
    // the items, and where the answer puts them.
    let asks = [
        (
            EncodeLists {
                encoders_places: Some(&[1]),
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                encoders_stalled: &[0],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                facts: &[other_class, HANDS],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                facts: &[no_end; 2],
                prefill_classes: &[0, 0],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            open,
            items,
            Some(placed_on(&[pair.rows(1).0, second], false)),
        ),
        (open, references, both.clone()),
        (open, as_one, Some(placed_on(&[second], true))),
        (open, items, Some(placed_on(&[first], false))),
        // The last ask: its second encoder is not ready from here on.
        (open, items, both.clone()),
    ];
    let ids = [
        "\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}", "\u{7}", "\u{8}", "\u{9}",
    ];
    for (id, (three, items, beside)) in ids.into_iter().zip(asks) {
        if id == "\u{9}" {
            trip(pair.encoder(1).1);
        }
        let stated = PlaceRequest {
            request_id: Some(id),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let told = pairs_of(&[pair.rows(0)]);
        let (_, asked) = host.asked_beside(&mut peer, &stated, told, beside).await;
        let own = host.engine.place(&stated).map(|placed| placed.profile);
        assert_ne!(own, Ok("controller"), "ask {id:?}");
        let placed = asked.place(&stated).map(|placed| placed.profile);
        assert_eq!(placed, own, "ask {id:?}");
        assert_eq!(
            report(&mut peer).await,
            released_whole(Reason::CommitFailed),
            "ask {id:?}"
        );
    }
    assert!(silent(&mut peer));
}

/// Facts or classes of another length than their list are the host's
/// mistake: its own engine declines a request with items for them, under
/// the column's name. Under a controller the host reads that decline word
/// for word, and its controller is asked nothing: facts longer than the
/// encoder list and shorter than it, classes longer than the prefill list
/// and shorter than it. The call does not ask such a request, and states
/// no cause. Where a column turns so across the wait, the answer is given
/// up, whatever it says: a pick, whose lease is released once as a commit
/// that failed, a shed and a queue. The call that says a word says that
/// no target held behind the pick, and none behind a refusal: the engine's
/// decline is that request's answer. Columns that fit are placed by the
/// answer, and so is a request whose items state no key, which reads
/// neither column: the host's own engine places both.
#[tokio::test(start_paused = true)]
async fn a_column_of_another_length_is_declined_as_the_hosts_engine_declines_it() {
    let mut peer = Peer::new(5);
    peer.read_hello().await;
    let pair = PairHost::of(encoding(), 2, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let open = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let facts = |facts| EncodeLists { facts, ..open };
    let classes = |prefill_classes| EncodeLists {
        prefill_classes,
        ..open
    };
    let stated = |id, three, items| PlaceRequest {
        request_id: Some(id),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = || {
        let beside = placed_on(&[pair.encoder(0).0], false);
        (pairs_of(&[pair.rows(0)]), Some(beside))
    };
    let wrong = [
        ("\u{1}", facts(&[HANDS; 3])),
        ("\u{2}", facts(&[HANDS; 1])),
        ("\u{3}", classes(&[1, 1, 1])),
        ("\u{4}", classes(&[1])),
    ];
    let column = |own: &Option<Unplaced>| {
        matches!(
            own,
            Some(Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: "encode-column",
                ..
            })
        )
    };
    for (id, three) in wrong {
        let stated = stated(id, three, items);
        let asked = host.ask(&stated).await;
        let unsent = poll(pin!(peer.requests.next())).is_pending();
        assert!(unsent, "ask {id:?}: no controller is asked");
        assert!(asked.unavailable().is_none(), "ask {id:?}: no cause");
        let own = host.engine.place(&stated).err();
        assert!(column(&own), "ask {id:?}: {own:?}");
        assert_eq!(asked.place(&stated).err(), own, "ask {id:?}");
        assert!(silent(&mut peer), "ask {id:?}");
    }

    // Asked over columns that fit, and stated again beside one that does
    // not: each answer is given up for the engine's decline.
    let fits = stated("\u{5}", open, items);
    let turned = stated("\u{5}", facts(&[HANDS; 3]), items);
    let own = host.engine.place(&turned).err();
    assert!(column(&own), "{own:?}");
    let (pick, beside) = told();
    let (_, asked) = host.asked_beside(&mut peer, &fits, pick, beside).await;
    let (placed, gave_up) = asked.place_saying(&turned);
    assert_eq!(placed.err(), own, "behind a pick");
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "a pick given up");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
    let unpicked = |outcome| {
        Answer::Decision(proto::Decision {
            outcome: Some(outcome),
            ..proto::Decision::default()
        })
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        ..proto::Shed::default()
    };
    let answers = [
        unpicked(Told::Shed(shed)),
        unpicked(Told::Queue(proto::Queue::default())),
    ];
    for told in answers {
        let (_, asked) = host.asked_beside(&mut peer, &fits, told, None).await;
        let (placed, gave_up) = asked.place_saying(&turned);
        assert_eq!(placed.err(), own, "behind a shed or a queue");
        // The engine's own decline is such a request's answer.
        assert_eq!(gave_up, None, "a refusal given up says no word");
    }
    assert!(silent(&mut peer), "one release: the pick's");

    let (told, beside) = told();
    let (_, asked) = host.asked_beside(&mut peer, &fits, told, beside).await;
    assert!(host.engine.place(&fits).is_ok());
    let placement = asked.place(&fits).expect("a placement");
    assert_eq!(placement.profile, "controller");
    assert_eq!(placement.encoders.workers().len(), 1);
    drop(placement);

    let no_key = stated("\u{6}", facts(&[HANDS; 3]), EncodeItems::default());
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked_beside(&mut peer, &no_key, told, None).await;
    assert!(host.engine.place(&no_key).is_ok());
    let placement = asked.place(&no_key).expect("a placement");
    assert_eq!(placement.profile, "controller");
    assert!(placement.encoders.workers().is_empty());
}

/// An encode request with items that names its worker is not asked: no
/// frame of the encode phase states the number, and the host's engine
/// holds the request's pair to that worker. Both sides of the pair here
/// are the plain ring, which reads the number. Three lists with no item
/// are asked as their pair, whose frame states the number.
#[tokio::test(start_paused = true)]
async fn an_encode_request_that_names_its_worker_is_the_hosts_to_decide() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let ring = "consistent_hashing";
    let document = PolicySpec::epd_presets("round_robin", ring, ring).expect("the presets");
    let pair = PairHost::of(engine_of(&document), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let headers = [(target::TARGET, "1")];
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let naming = |encode| PlaceRequest {
        headers: &headers,
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let with_items = PlaceRequest {
        request_id: Some(ID),
        ..naming(Some(items))
    };
    let asked = host.ask(&with_items).await;
    let unsent = poll(pin!(peer.requests.next())).is_pending();
    assert!(
        unsent,
        "an encode request that names its worker is not asked"
    );
    let placed =
        |placed: Placement<'_>| (placed.profile.to_owned(), placed.worker.url().to_owned());
    let own = host.engine.place(&with_items).map(placed);
    assert_eq!(asked.place(&with_items).map(placed), own);
    assert!(silent(&mut peer));

    let no_item = PlaceRequest {
        request_id: Some(ID),
        ..naming(None)
    };
    let sent = host.frame(&mut peer, &no_item);
    assert_eq!((sent.named_worker, sent.encode.is_none()), (Some(1), true));
}

/// An encode request with items whose number no side of its pair reads
/// is asked, and its frame states the number as the request carries it.
/// Under the stock rotation on every side, with the target source in the
/// view, the header is carried for nothing under this host's document.
/// The frame holds the request's items and the number: its controller
/// judges the number by the document it decides the frame under.
#[tokio::test(start_paused = true)]
async fn an_encode_request_whose_number_no_side_reads_is_asked() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let turns = "round_robin";
    let mut document = PolicySpec::epd_presets(turns, turns, turns).expect("the presets");
    target::names_target(&mut document);
    let pair = PairHost::of(engine_of(&document), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let headers = [(target::TARGET, "1")];
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let with_items = PlaceRequest {
        headers: &headers,
        encode: Some(items),
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let sent = host.frame(&mut peer, &with_items);
    assert_eq!((sent.named_worker, sent.encode.is_some()), (Some(1), true));
}
