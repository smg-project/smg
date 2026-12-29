use smg_worker::runtime::StallReason;

use super::*;
use crate::{engine::in_process::lists::PLACE_SEARCHES, worker_host::OBJECT_LOOKUPS};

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
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let pair = PairHost::new(2, &peer);
    let gate = |full, no_room| Gate {
        full,
        no_room,
        asked: RefCell::default(),
    };
    let (open, full, no_room) = (gate(9, 9), gate(1, 9), gate(9, 1));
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
        pair.lists(&no_room),
    ];
    let ids = ["\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}"];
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
async fn a_pair_its_host_holds_back_keeps_its_lease_by_the_word_of_an_encode() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(1, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &request, told).await;
    let placement = asked.place(&request).expect("a placement");
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let side_of = |frame: Frame| {
        let Frame::Dispatched(said) = frame else {
            panic!("a dispatch: {frame:?}");
        };
        (said.lease_id, proto::Side::try_from(said.side))
    };

    pair.decode.held_back();
    let held = side_of(report(&mut peer).await);
    assert_eq!(held, (LEASE, Ok(proto::Side::Encode)));

    let (worker, unsent, _) = pair.prefill.unsent();
    let mut unsent = unsent.expect("the prefill owes its send");
    let guard = unsent.ahead(worker, None);
    let _sent = unsent.sent(guard);
    let sent = side_of(report(&mut peer).await);
    assert_eq!(sent, (LEASE, Ok(proto::Side::Prefill)));
    pair.decode.held_back();
    assert!(silent(&mut peer), "a pair on its way is not held back");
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
struct WaitingGate {
    full: usize,
    no_room: usize,
}

impl PairAdmission for WaitingGate {
    fn has_capacity(&self, prefill: usize) -> bool {
        prefill != self.full
    }

    fn has_room(&self, decode: usize) -> bool {
        decode != self.no_room
    }

    fn waits_for_room(&self, _: usize, _: usize) -> bool {
        true
    }
}

#[derive(Debug)]
struct AllDecodesFull {
    waits: bool,
}

impl PairAdmission for AllDecodesFull {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        false
    }

    fn waits_for_room(&self, _: usize, _: usize) -> bool {
        self.waits
    }
}

#[tokio::test(start_paused = true)]
async fn a_full_waiting_pair_keeps_its_controller_pick() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let gate = WaitingGate {
        full: 9,
        no_room: 1,
    };
    let stated = PairHost::request("\u{1}", pair.lists(&gate));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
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
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_full_primary_takes_an_open_alternate_under_the_controller_lease() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let gate = WaitingGate {
        full: 9,
        no_room: 1,
    };
    let checked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        checked.borrow_mut().push(worker.url().to_owned());
        true
    };
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{1}", pair.lists(&gate))
    };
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
    let expected = [pair.workers(0).0, pair.workers(0).1].map(|w| w.url().to_owned());
    assert_eq!(*checked.borrow(), expected);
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
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn all_full_waiting_targets_keep_the_first_usable_controller_pick() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let full = AllDecodesFull { waits: true };
    let checked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        checked.borrow_mut().push(worker.url().to_owned());
        true
    };
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{1}", pair.lists(&full))
    };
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
    let expected = [pair.workers(0).0, pair.workers(1).1].map(|w| w.url().to_owned());
    assert_eq!(*checked.borrow(), expected);
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_tripped_full_target_is_skipped_without_a_breaker_veto_while_an_open_one_vetoes() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    pair.host.link.say_breaker_vetoes();
    let full = AllDecodesFull { waits: true };

    trip(pair.workers(1).1);
    let stated = PairHost::request("\u{1}", pair.lists(&full));
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("healthy full alternate kept");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(0).1)));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected dispatch with no breaker veto on full tripped decode");
    };
    assert_eq!(sent.target_index, 1);
    drop(placement);
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
    assert!(matches!(report(&mut peer).await, Frame::Released(_)));
    assert!(silent(&mut peer));

    trip(pair.workers(1).0);
    let stated = PairHost::request("\u{2}", pair.lists(&full));
    let (_, asked) = pair
        .host
        .asked(
            &mut peer,
            &stated,
            pairs_of(&[(pair.rows(1).0, pair.rows(0).1)]),
        )
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
    assert!(silent(&mut peer));

    let stated = PairHost::request("\u{3}", pair.lists(&Open));
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let placement = placed.expect("open alternate taken");
    let Frame::Veto(veto) = report(&mut peer).await else {
        panic!("open tripped decode must emit a breaker veto");
    };
    assert_eq!(veto.worker_id, pair.rows(1).1 .0);
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_unusable_full_target_is_rejected_for_admits_runtime_and_hard_gates() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let rows = [(1, 1, 1), (1, 2, 2), (1, 1, 1), (1, 2, 2)];
    let pair = held_lists::held_pair(paired(), &peer, 2, &rows).paired_with_all();
    let full = AllDecodesFull { waits: true };

    let blocked = pair.workers(1).1.url().to_owned();
    let admits = |worker: &dyn Worker| worker.url() != blocked;
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{1}", pair.lists(&full))
    };
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("compatible full alternate kept");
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
    assert!(matches!(report(&mut peer).await, Frame::Released(_)));

    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{2}", pair.lists(&full))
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

    let stated = held_lists::pair_held("\u{3}", pair.lists(&full), 1);
    let (_, asked) = pair
        .host
        .asked(
            &mut peer,
            &stated,
            pairs_of(&[(pair.rows(0).0, pair.rows(1).1)]),
        )
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let stated = held_lists::pair_held("\u{4}", pair.lists(&full), 1);
    let (_, asked) = pair
        .host
        .asked(
            &mut peer,
            &stated,
            pairs_of(&[(pair.rows(1).0, pair.rows(0).1)]),
        )
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let full_prefill = WaitingGate {
        full: 1,
        no_room: 1,
    };
    let stated = PairHost::request("\u{5}", pair.lists(&full_prefill));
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

    pair.workers(1).1.set_status(WorkerStatus::NotReady);
    let stated = PairHost::request("\u{6}", pair.lists(&full));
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
    pair.workers(1).1.set_status(WorkerStatus::Ready);

    for (id, stalled) in [("\u{7}", pair.workers(1).1), ("\u{8}", pair.workers(1).0)] {
        stalled.set_stall(Some(StallReason::Wedged));
        let stated = PairHost::request(id, pair.lists(&full));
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
        stalled.set_stall(None);
    }
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_overloaded_full_target_is_kept_as_one_with_room_is() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let full = AllDecodesFull { waits: true };
    let (prefill, decode) = pair.workers(1);
    let gates: [(&str, &dyn PairAdmission); 2] = [("with room", &Open), ("full", &full)];
    let mut ids = ["\u{1}", "\u{2}", "\u{3}", "\u{4}"].into_iter();
    for (side, overloaded) in [("prefill", prefill), ("decode", decode)] {
        overloaded.set_overloaded(true);
        for (gate, lists) in gates {
            let id = ids.next().expect("one id a case");
            let stated = PairHost::request(id, pair.lists(lists));
            let told = pairs_of(&[pair.rows(1)]);
            let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
            let (placed, gave_up) = asked.place_saying(&stated);
            assert_eq!(gave_up, None, "an overloaded {side}, {gate}");
            let placement = placed.expect("the controller's pair");
            assert_eq!(placement.profile, "controller");
            drop(placement);
            assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
        }
        overloaded.set_overloaded(false);
    }
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_full_target_is_looked_up_again_only_when_it_is_kept_and_never_searched_for() {
    #[derive(Debug, Default)]
    struct Counting {
        waits: bool,
        asked: RefCell<Vec<(usize, usize)>>,
    }

    fn lookups_and_searches() -> (usize, usize) {
        (OBJECT_LOOKUPS.take(), PLACE_SEARCHES.take())
    }

    impl PairAdmission for Counting {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            false
        }

        fn waits_for_room(&self, _: usize, _: usize) -> bool {
            self.asked.borrow_mut().push(lookups_and_searches());
            self.waits
        }
    }

    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 3, 0, &peer).paired_with_all();
    let host = &pair.host;

    let never = Counting::default();
    let stated = PairHost::request("\u{1}", pair.lists(&never));
    let told = pairs_of(&[pair.rows(0), pair.rows(1)]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let _ = lookups_and_searches();
    let (_, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(
        *never.asked.borrow(),
        [(4, 4), (0, 0)],
        "the first pass looks up two pairs, the second none"
    );
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let waits = Counting {
        waits: true,
        ..Counting::default()
    };
    let stated = PairHost::request("\u{4}", pair.lists(&waits));
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let _ = lookups_and_searches();
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    assert_eq!(*waits.asked.borrow(), [(2, 2)]);
    assert_eq!(
        lookups_and_searches(),
        (2, 0),
        "the kept pair is compared at its places, not searched for"
    );
    drop(placed);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    let full = AllDecodesFull { waits: true };
    for (id, at, row, left) in [
        ("\u{2}", 1, pair.rows(1).1, pair.workers(1).1),
        ("\u{3}", 2, pair.rows(2).0, pair.workers(2).0),
    ] {
        let removed = Cell::new(false);
        // Asked after the worker's state was read: only the last lookup sees that it left.
        let admits = |worker: &dyn Worker| {
            if worker.url() == left.url() && !removed.replace(true) {
                let object = host.objects.object(row).expect("the row's object");
                let stood = host.objects.row_of(&object).expect("the row stands");
                let gone = host.objects.remove(&host.store, row, stood.revision);
                assert!(gone.is_some(), "ask {id:?}");
            }
            true
        };
        let stated = PlaceRequest {
            admits: Some(&admits),
            ..PairHost::request(id, pair.lists(&full))
        };
        let told = pairs_of(&[pair.rows(at)]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let (_, gave_up) = asked.place_saying(&stated);
        assert!(removed.get());
        assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "ask {id:?}");
        assert_eq!(
            report(&mut peer).await,
            released_whole(Reason::CommitFailed)
        );
    }
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_zero_wait_full_target_is_given_up_for_pairs_and_epd() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let zero_wait = AllDecodesFull { waits: false };
    let waiting = AllDecodesFull { waits: true };

    let stated = PairHost::request("\u{1}", pair.lists(&zero_wait));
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

    let mut epd_peer = Peer::new(2);
    epd_peer.read_hello().await;
    let epd = PairHost::of(encoding(), 2, 2, &epd_peer).paired_with_all();
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let hands = [HANDS; 2];
    let beside = || Some(placed_on(&[epd.encoder(1).0, epd.encoder(0).0], false));

    let blocked = epd.workers(1).1.url().to_owned();
    let blocked_asks = RefCell::new(0usize);
    let epd_admits = |worker: &dyn Worker| {
        if worker.url() == blocked {
            *blocked_asks.borrow_mut() += 1;
            return false;
        }
        true
    };
    let zero_lists = EncodeLists::of(epd.lists(&zero_wait), epd.encoders.lent(), &hands, &[1, 1]);
    let zero_epd = PlaceRequest {
        request_id: Some("\u{2}"),
        encode: Some(items),
        admits: Some(&epd_admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(zero_lists))
    };
    let (_, asked) = epd
        .host
        .asked_beside(&mut epd_peer, &zero_epd, pairs_of(&[epd.rows(1)]), beside())
        .await;
    let (placed, gave_up) = asked.place_saying(&zero_epd);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("epd local fallback").profile, "controller");
    assert_eq!(*blocked_asks.borrow(), 1);
    assert_eq!(
        report(&mut epd_peer).await,
        released_whole(Reason::CommitFailed)
    );

    let wait_lists = EncodeLists::of(epd.lists(&waiting), epd.encoders.lent(), &hands, &[1, 1]);
    let wait_epd = PlaceRequest {
        request_id: Some("\u{3}"),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(wait_lists))
    };
    let (_, asked) = epd
        .host
        .asked_beside(&mut epd_peer, &wait_epd, pairs_of(&[epd.rows(1)]), beside())
        .await;
    let (placed, gave_up) = asked.place_saying(&wait_epd);
    assert_eq!(gave_up, None);
    let placement = placed.expect("waiting epd kept");
    assert_eq!(placement.profile, "controller");
    drop(placement);
    assert!(matches!(
        report(&mut epd_peer).await,
        Frame::Dispatched(said) if said.side == i32::from(proto::Side::Encode)
    ));
    assert_eq!(
        report(&mut epd_peer).await,
        released_whole(Reason::Abandoned)
    );
    assert!(silent(&mut epd_peer));
}

#[tokio::test(start_paused = true)]
async fn a_full_target_whose_decode_cannot_wait_is_skipped_for_a_waiting_alternate() {
    #[derive(Debug)]
    struct OnlyDecodeWaits(usize);

    impl PairAdmission for OnlyDecodeWaits {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            false
        }

        fn waits_for_room(&self, _: usize, decode: usize) -> bool {
            decode == self.0
        }
    }

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();
    let gate = OnlyDecodeWaits(0);
    let checked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        checked.borrow_mut().push(worker.url().to_owned());
        true
    };
    let stated = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request("\u{1}", pair.lists(&gate))
    };
    let told = pairs_of(&[(pair.rows(0).0, pair.rows(1).1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("waiting full alternate kept");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(0).1)));
    let expected = [pair.workers(0).0, pair.workers(0).1].map(|w| w.url().to_owned());
    assert_eq!(*checked.borrow(), expected);
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("waiting alternate dispatch");
    };
    assert_eq!(sent.target_index, 1);
    drop(placement);
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
    assert!(matches!(report(&mut peer).await, Frame::Released(_)));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_counting_gate_asks_capacity_and_room_at_most_once_per_target() {
    #[derive(Debug)]
    struct CountingGate {
        full_prefill: usize,
        full_decode: usize,
        capacity_asks: RefCell<Vec<usize>>,
        room_asks: RefCell<Vec<usize>>,
        wait_asks: RefCell<Vec<(usize, usize)>>,
    }

    impl CountingGate {
        fn new(full_prefill: usize, full_decode: usize) -> Self {
            Self {
                full_prefill,
                full_decode,
                capacity_asks: RefCell::default(),
                room_asks: RefCell::default(),
                wait_asks: RefCell::default(),
            }
        }
    }

    impl PairAdmission for CountingGate {
        fn has_capacity(&self, prefill: usize) -> bool {
            self.capacity_asks.borrow_mut().push(prefill);
            prefill != self.full_prefill
        }

        fn has_room(&self, decode: usize) -> bool {
            self.room_asks.borrow_mut().push(decode);
            decode != self.full_decode
        }

        fn waits_for_room(&self, prefill: usize, decode: usize) -> bool {
            self.wait_asks.borrow_mut().push((prefill, decode));
            true
        }
    }

    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer).paired_with_all();

    let single_full = CountingGate::new(9, 1);
    let stated = PairHost::request("\u{1}", pair.lists(&single_full));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let placement = placed.expect("full target kept");
    assert_eq!(*single_full.capacity_asks.borrow(), [1]);
    assert_eq!(*single_full.room_asks.borrow(), [1]);
    assert_eq!(*single_full.wait_asks.borrow(), [(1, 1)]);
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    let full_then_open = CountingGate::new(9, 1);
    let stated = PairHost::request("\u{2}", pair.lists(&full_then_open));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(1), pair.rows(0)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let placement = placed.expect("open alternate kept");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(0).1)));
    assert_eq!(*full_then_open.capacity_asks.borrow(), [1, 0]);
    assert_eq!(*full_then_open.room_asks.borrow(), [1, 0]);
    assert!(full_then_open.wait_asks.borrow().is_empty());
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    let cap_fail_then_full = CountingGate::new(0, 1);
    let stated = PairHost::request("\u{3}", pair.lists(&cap_fail_then_full));
    let (_, asked) = pair
        .host
        .asked(&mut peer, &stated, pairs_of(&[pair.rows(0), pair.rows(1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, None);
    let placement = placed.expect("second target kept");
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|decode| Arc::ptr_eq(decode, pair.workers(1).1)));
    assert_eq!(*cap_fail_then_full.capacity_asks.borrow(), [0, 1]);
    assert_eq!(*cap_fail_then_full.room_asks.borrow(), [1]);
    assert_eq!(*cap_fail_then_full.wait_asks.borrow(), [(1, 1)]);
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
    assert!(silent(&mut peer));
}
