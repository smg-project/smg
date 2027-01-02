use super::*;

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

    // The first target names a decode row for prefill, so dispatch must use the second index.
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

#[tokio::test(start_paused = true)]
async fn an_encode_request_that_names_its_worker_is_asked_with_its_number() {
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let ring = "consistent_hashing";
    let document = PolicySpec::epd_presets("round_robin", ring, ring).expect("the presets");
    let pair = PairHost::of(engine_of(&document), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let mixed = [
        Identity::plain("img-0"),
        Identity::NONE,
        Identity::hashed(7),
    ];
    let items = EncodeItems {
        keys: &mixed,
        ..EncodeItems::default()
    };
    let request = |id, headers, encode| PlaceRequest {
        request_id: Some(id),
        headers,
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };

    let target_one = [(target::TARGET, "1")];
    let with_items = request("\u{1}", &target_one, Some(items));
    let told = pairs_of(&[pair.rows(1)]);
    let beside = Some(placed_on(
        &[pair.encoder(0).0, pair.encoder(1).0, pair.encoder(0).0],
        false,
    ));
    let (sent, asked) = host
        .asked_beside(&mut peer, &with_items, told, beside)
        .await;
    assert_eq!(sent.named_worker, Some(1));
    let encoded = sent.encode.expect("an encode request's items");
    let forms: Vec<bool> = encoded.keys.iter().map(|key| key.form.is_some()).collect();
    assert_eq!(forms, [true, false, true], "mixed keyed and unkeyed items");
    let placement = asked.place(&with_items).expect("a controller placement");
    assert_eq!(placement.profile, "controller");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    assert!(Arc::ptr_eq(
        placement.decode.as_ref().expect("a pair's decode"),
        decode
    ));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 3);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    assert!(Arc::ptr_eq(&encoders[1], pair.encoder(1).1));
    assert!(Arc::ptr_eq(&encoders[2], pair.encoder(0).1));
    assert!(matches!(
        report(&mut peer).await,
        Frame::Dispatched(said) if said.side == i32::from(proto::Side::Encode)
    ));
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    let bad_target = [(target::TARGET, "one")];
    let bad = request("\u{2}", &bad_target, Some(items));
    let shed = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(proto::Shed {
            reason: proto::ShedReason::NoEndpoints.into(),
            emptied_by: TARGET_WORKER.to_owned(),
            retry_after_secs: 1,
            ..proto::Shed::default()
        })),
        ..proto::Decision::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &bad, shed, None).await;
    assert_eq!(
        (sent.named_worker, sent.encode.is_some()),
        (Some(u32::MAX), true)
    );
    assert_eq!(asked.place(&bad).err(), Some(target::MISSED));

    let empty_target = [(target::TARGET, "")];
    let sent = host.frame(&mut peer, &request("\u{3}", &empty_target, Some(items)));
    assert_eq!((sent.named_worker, sent.encode.is_some()), (None, true));

    let sent = host.frame(&mut peer, &request("\u{4}", &target_one, None));
    assert_eq!((sent.named_worker, sent.encode.is_none()), (Some(1), true));
}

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

#[tokio::test(start_paused = true)]
async fn a_named_encode_retry_resolves_tried_rows_without_scanning_the_pools() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::{
        registry::{Generation, RoutingPool, RoutingSnapshot},
        test_support::counting_url_reads,
    };

    use crate::engine::Role;

    const COUNT: usize = 32;
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let ring = "consistent_hashing";
    let document = PolicySpec::epd_presets("round_robin", ring, ring).expect("the presets");
    let host = Host::stating(engine_of(&document), COUNT * 3, &peer, |at, stated| {
        stated.wire_modes = WireModes::GRPC;
        stated.role = match at / COUNT {
            0 => Role::Prefill,
            1 => Role::Decode,
            _ => Role::Encode,
        };
    });
    let url_reads = Arc::new(AtomicUsize::new(0));
    let wrapped: Arc<[Arc<dyn Worker>]> = host
        .workers
        .iter()
        .map(|worker| counting_url_reads(Arc::clone(worker), Arc::clone(&url_reads)))
        .collect();
    let snapshot = RoutingSnapshot::of(Arc::clone(&wrapped));
    let narrowed_snapshot = RoutingSnapshot::of(wrapped[..17].iter().cloned().collect());
    url_reads.store(0, Ordering::Relaxed);
    let published = |snap: &RoutingSnapshot, pool: RoutingPool| {
        PublishedList::with_facts(Arc::clone(snap.pool(pool)), |_| FixedFacts::default())
            .with_member_index(snap.pool_member_index(pool).cloned())
    };
    let prefills = published(&snapshot, RoutingPool::GrpcPrefill);
    let decodes = published(&snapshot, RoutingPool::GrpcDecode);
    let encoders = published(&snapshot, RoutingPool::GrpcEncode);
    let narrowed_prefills = published(&narrowed_snapshot, RoutingPool::GrpcPrefill);
    assert_eq!(prefills.workers().len(), COUNT);
    assert_eq!(decodes.workers().len(), COUNT);
    assert_eq!(encoders.workers().len(), COUNT);
    assert_eq!(narrowed_prefills.workers().len(), 17);
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "publishing lists reads no worker URLs"
    );
    let own: Vec<[u32; 1]> = (0..).take(COUNT).map(|place| [place]).collect();
    let pair_classes = PartnerClasses::number(COUNT, own.iter().map(|own| &own[..]));
    let facts = [HANDS; COUNT];
    let classes = [1u32; COUNT];
    let headers = [(target::TARGET, "1")];
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };

    let three = EncodeLists::of(
        PairLists::of(prefills.lent(), decodes.lent(), &pair_classes, &Open),
        encoders.lent(),
        &facts,
        &classes,
    );
    let first = PlaceRequest {
        request_id: Some("\u{0}"),
        headers: &headers,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let sent = host.frame(&mut peer, &first);
    assert_eq!((sent.named_worker, sent.encode.is_some()), (Some(1), true));
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "first attempt with empty tried reads no worker URLs"
    );

    let tried = [worker_id(host.workers[17].as_ref())];
    let retry = PlaceRequest {
        request_id: Some("\u{1}"),
        headers: &headers,
        attempt: 1,
        tried: &tried,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let sent = host.frame(&mut peer, &retry);
    let sent_facts = sent.facts.expect("the request's facts");
    assert_eq!((sent.named_worker, sent.encode.is_some()), (Some(1), true));
    assert_eq!(sent_facts.tried, [host.rows[17].0]);
    assert!(
        url_reads.load(Ordering::Relaxed) <= tried.len(),
        "resolving one tried worker across {} pooled workers read {} URLs",
        COUNT * 3,
        url_reads.load(Ordering::Relaxed)
    );

    let unknown = [WorkerId(5)];
    url_reads.store(0, Ordering::Relaxed);
    let missing = PlaceRequest {
        request_id: Some("\u{2}"),
        tried: &unknown,
        ..retry
    };
    let sent = host.frame(&mut peer, &missing);
    assert!(sent.facts.expect("the request's facts").tried.is_empty());
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "an unknown tried id scans no pool"
    );

    let narrowed_classes = PartnerClasses::number(COUNT, own[..17].iter().map(|own| &own[..]));
    let narrowed = EncodeLists::of(
        PairLists::of(
            narrowed_prefills.lent(),
            decodes.lent(),
            &narrowed_classes,
            &Open,
        ),
        encoders.lent(),
        &facts,
        &classes[..17],
    );
    url_reads.store(0, Ordering::Relaxed);
    let outside = PlaceRequest {
        request_id: Some("\u{3}"),
        headers: &headers,
        attempt: 1,
        tried: &tried,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(narrowed))
    };
    let sent = host.frame(&mut peer, &outside);
    assert!(sent.facts.expect("the request's facts").tried.is_empty());
    assert_eq!(
        url_reads.load(Ordering::Relaxed),
        0,
        "a tried worker outside the request's lists is omitted without scanning"
    );
}

#[tokio::test(start_paused = true)]
async fn controller_encode_answer_validates_decode_membership_in_o1_with_place_flags() {
    use crate::engine::{take_decode_place_searches, DecodePlaceSearches};

    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(4, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated_places: &'static [u32] = &[0, 2];
    let served_flags: &'static [bool] = &[true, false, true, false];
    let debug_check = usize::from(cfg!(debug_assertions));

    let build = |id, places: Option<&'static [u32]>, flags: Option<&'static [bool]>| {
        let mut lists = pair.lists(&Open);
        lists.decode_places = places;
        let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1; 4]);
        PlaceRequest {
            request_id: Some(id),
            encode: Some(items),
            decode_place_flags: flags,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        }
    };

    // Without flags, validation falls back to binary search over decode_places.
    let without_flags = build("\u{1}", Some(stated_places), None);
    let (_, asked) = host
        .asked_beside(
            &mut peer,
            &without_flags,
            pairs_of(&[pair.rows(2)]),
            Some(placed_on(&[pair.encoder(0).0], false)),
        )
        .await;
    let _ = take_decode_place_searches();
    let placed = asked.place(&without_flags).expect("served decode 2");
    assert!(Arc::ptr_eq(
        placed.decode.as_ref().expect("decode"),
        pair.workers(2).1
    ));
    assert_eq!(
        take_decode_place_searches(),
        DecodePlaceSearches {
            lookups: 1,
            debug_checks: 0,
        }
    );
    drop(placed);

    // With flags lent, served decode 2 validates in O(1) with zero production binary searches.
    let with_flags = build("\u{2}", Some(stated_places), Some(served_flags));
    let (_, asked) = host
        .asked_beside(
            &mut peer,
            &with_flags,
            pairs_of(&[pair.rows(2)]),
            Some(placed_on(&[pair.encoder(0).0], false)),
        )
        .await;
    let _ = take_decode_place_searches();
    let placed = asked.place(&with_flags).expect("served decode 2 via flags");
    assert!(Arc::ptr_eq(
        placed.decode.as_ref().expect("decode"),
        pair.workers(2).1
    ));
    assert_eq!(
        take_decode_place_searches(),
        DecodePlaceSearches {
            lookups: 0,
            debug_checks: debug_check,
        }
    );
    drop(placed);

    // Unserved decode 1 is rejected without fallback and with zero production binary searches.
    let (_, asked) = host
        .asked_beside(
            &mut peer,
            &with_flags,
            pairs_of(&[pair.rows(1)]),
            Some(placed_on(&[pair.encoder(0).0], false)),
        )
        .await;
    let _ = take_decode_place_searches();
    assert!(asked.place_saying_without_fallback(&with_flags).0.is_err());
    assert_eq!(
        take_decode_place_searches(),
        DecodePlaceSearches {
            lookups: 0,
            debug_checks: debug_check,
        }
    );

    // Empty flags reject every decode in O(1) with zero production binary searches.
    let none_served = build("\u{3}", Some(&[]), Some(&[]));
    let (_, asked) = host
        .asked_beside(
            &mut peer,
            &none_served,
            pairs_of(&[pair.rows(0)]),
            Some(placed_on(&[pair.encoder(0).0], false)),
        )
        .await;
    let _ = take_decode_place_searches();
    assert!(asked.place_saying_without_fallback(&none_served).0.is_err());
    assert_eq!(
        take_decode_place_searches(),
        DecodePlaceSearches {
            lookups: 0,
            debug_checks: debug_check,
        }
    );
}
