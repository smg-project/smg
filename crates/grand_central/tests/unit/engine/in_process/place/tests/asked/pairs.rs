use super::*;

#[tokio::test(start_paused = true)]
async fn a_controllers_pair_is_placed_on_the_hosts_two_objects() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    let ((prefill, decode), (tried, _)) = (pair.rows(1), pair.workers(2));
    let tried = [worker_id(tried.as_ref()), WorkerId(5)];
    let stated = || PlaceRequest {
        attempt: 1,
        tried: &tried,
        decode_again: true,
        ..PairHost::request(ID, pair.lists(&Open))
    };
    let told = pairs_of(&[(prefill, decode), pair.rows(0)]);
    let (facts, asked) = pair.host.asked(&mut peer, &stated(), told).await;
    assert_eq!(facts.phase, i32::from(proto::Phase::Prefill));
    assert_eq!(facts.tried, [pair.rows(2).0 .0]);

    let mut placement = asked.place(&stated()).expect("a placement");
    let (worker, beside) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, beside));
    assert_eq!(
        (placement.id(), placement.decode_id()),
        (worker_id(worker.as_ref()), Some(worker_id(beside.as_ref())))
    );
    assert_eq!(
        (placement.profile, placement.decode_profile),
        ("controller", Some("controller"))
    );
    assert!(placement.owes_events() && !placement.decode_chosen());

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
    let heard = [
        ("sent", first, 0),
        ("sent", second, 0),
        ("ended", second, decode.0),
        ("ended", first, prefill.0),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_pairs_target_holds_where_the_hosts_own_word_lets_it_through() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(4, &peer);
    let gate = Gate {
        full: 1,
        no_room: 9,
        asked: RefCell::default(),
    };
    let told = pairs_of(&[pair.rows(0), pair.rows(1), pair.rows(2), pair.rows(3)]);
    let first = PairHost::request(ID, pair.lists(&gate));
    let (_, asked) = pair.host.asked(&mut peer, &first, told).await;

    trip(pair.workers(0).1);
    let ruled = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        ruled.borrow_mut().push(worker.url().to_owned());
        true
    };
    let again = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request(
            ID,
            PairLists {
                prefill_stalled: &[2],
                ..pair.lists(&gate)
            },
        )
    };
    let mut placement = asked.place(&again).expect("a placement");
    let (worker, beside) = pair.workers(3);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|placed| Arc::ptr_eq(placed, beside)));
    let gates = [
        ("capacity", 0),
        ("room", 0),
        ("capacity", 1),
        ("capacity", 3),
        ("room", 3),
    ];
    assert_eq!(*gate.asked.borrow(), gates);
    let urls = [pair.workers(0).0, worker, beside].map(|worker| worker.url().to_owned());
    assert_eq!(*ruled.borrow(), urls);
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("a dispatch");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 3));
}

#[tokio::test(start_paused = true)]
async fn a_pair_no_target_of_which_holds_is_given_up_and_the_host_decides() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    let across = (pair.rows(0).0, pair.rows(1).1);
    let told = pairs_of(&[across, pair.rows(1), pair.rows(2)]);
    let first = PairHost::request(ID, pair.lists(&Open));
    let (_, asked) = pair.host.asked(&mut peer, &first, told).await;

    let refused = pair.workers(2).1.url().to_owned();
    let admits = |worker: &dyn Worker| worker.url() != refused;
    let stated = || PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request(
            ID,
            PairLists {
                decode_places: Some(&[0, 2]),
                ..pair.lists(&Open)
            },
        )
    };
    let own = pair
        .host
        .engine
        .place(&stated())
        .map(|placed| placed.profile);
    assert_ne!(own, Ok("controller"));
    let (placed, gave_up) = asked.place_saying(&stated());
    assert_eq!(placed.map(|placed| placed.profile), own);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "a pair's word");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
}

#[tokio::test(start_paused = true)]
async fn each_word_of_a_pairs_host_refuses_a_target_by_itself() {
    let mut peer = Peer::new(5);
    peer.read_hello().await;
    let pair = PairHost::new(2, &peer);
    let gate = |full, no_room| Gate {
        full,
        no_room,
        asked: RefCell::default(),
    };
    let (open, full) = (gate(9, 9), gate(1, 9));
    let lists = pair.lists(&open);
    let words = [
        PairLists {
            prefill_places: Some(&[0]),
            ..lists
        },
        PairLists {
            decode_places: Some(&[0]),
            ..lists
        },
        PairLists {
            prefill_stalled: &[1],
            ..lists
        },
        PairLists {
            decode_stalled: &[1],
            ..lists
        },
        pair.lists(&full),
    ];
    let ids = ["\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}"];
    for (id, lists) in ids.into_iter().zip(words) {
        let stated = PairHost::request(id, lists);
        let told = pairs_of(&[pair.rows(1)]);
        let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
        let own = pair.host.engine.place(&stated);
        let own = own.map(|placed| placed.profile);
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
async fn an_answer_of_another_kind_than_its_request_is_given_up() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::new(2, &peer);
    let host = &pair.host;
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let stated = PairHost::request("\u{2}", pair.lists(&Open));
    let told = pick_of(&[pair.rows(0).0]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let own = host.engine.place(&stated).map(|placed| placed.profile);
    assert_eq!(asked.place(&stated).map(|placed| placed.profile), own);
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert!(silent(&mut peer));
}

#[derive(Debug)]
struct AllDecodesFull;

impl PairAdmission for AllDecodesFull {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        false
    }
}

#[derive(Debug)]
struct ZeroWaitDecodesFull;

impl PairAdmission for ZeroWaitDecodesFull {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        false
    }

    fn waits_for_room(&self) -> bool {
        false
    }
}

#[tokio::test(start_paused = true)]
async fn a_pair_keeps_its_controller_pick_when_decode_has_no_room_and_prefers_an_open_alternate() {
    let mut peer = Peer::new(7);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let no_room_one = Gate {
        full: 9,
        no_room: 1,
        asked: RefCell::default(),
    };

    // Single target whose decode has no free local room: keep controller decision and lease.
    let stated = PairHost::request("\u{1}", pair.lists(&no_room_one));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None, "full local decode window is backpressure");
    let mut placement = placed.expect("controller pair kept");
    assert_eq!(
        (placement.profile, placement.decode_profile),
        ("controller", Some("controller"))
    );
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(1).0));
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(1).1)));
    assert!(silent(&mut peer));
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    let Frame::Dispatched(prefill_sent) = report(&mut peer).await else {
        panic!("prefill dispatch");
    };
    let Frame::Dispatched(decode_sent) = report(&mut peer).await else {
        panic!("decode dispatch");
    };
    assert_eq!(
        (prefill_sent.target_index, decode_sent.target_index),
        (0, 0)
    );
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    // Two targets, primary decode full and alternate open: take the open alternate under the lease.
    let stated = PairHost::request("\u{2}", pair.lists(&no_room_one));
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("open alternate kept");
    assert_eq!(placement.profile, "controller");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(0).0));
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(0).1)));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("alternate dispatch");
    };
    assert_eq!(sent.target_index, 1);
    drop(placement);
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
    assert_eq!(
        report(&mut peer).await,
        Frame::Released(proto::Released {
            what: Some(proto::released::What::LeaseId(LEASE)),
            reason: Reason::Abandoned.into(),
            side: proto::Side::Decode.into(),
        })
    );

    // Every target full: keep primary controller pick, and release cleanly if dropped unsent.
    let stated = PairHost::request("\u{3}", pair.lists(&AllDecodesFull));
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let placement = placed.expect("primary kept when all decodes full");
    assert_eq!(placement.profile, "controller");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(1).1)));
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    // Unusable primary (incompatible via `admits`) is still skipped even when all decodes are full.
    let blocked = pair.workers(1).1.url().to_owned();
    let admits = |worker: &dyn Worker| worker.url() != blocked;
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{4}", pair.lists(&AllDecodesFull))
    };
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("compatible full alternate kept");
    assert_eq!(placement.profile, "controller");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(0).1)));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("compatible alternate dispatch");
    };
    assert_eq!(sent.target_index, 1);
    drop(placement);
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
    assert_eq!(
        report(&mut peer).await,
        Frame::Released(proto::Released {
            what: Some(proto::released::What::LeaseId(LEASE)),
            reason: Reason::Abandoned.into(),
            side: proto::Side::Decode.into(),
        })
    );

    // Genuinely incompatible single target still fails commit and falls back locally.
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{5}", pair.lists(&AllDecodesFull))
    };
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    // Tripped decode still fails commit even when decode admission has no room.
    trip(pair.workers(1).1);
    let stated = PairHost::request("\u{6}", pair.lists(&AllDecodesFull));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    // Full decode under zero-wait admission is given up instead of retained.
    let stated = PairHost::request("\u{7}", pair.lists(&ZeroWaitDecodesFull));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(0)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
    assert!(silent(&mut peer));
}
