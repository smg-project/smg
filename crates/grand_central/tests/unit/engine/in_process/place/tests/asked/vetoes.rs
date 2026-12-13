//! Breaker vetoes the host reports and overload fallbacks it accepts.

use super::*;
use crate::engine::LiftedVeto;

fn overload_fallback(mut answer: Answer) -> Answer {
    let Answer::Decision(decision) = &mut answer else {
        panic!("a pick is a decision");
    };
    decision.trace = Some(proto::Trace {
        lifted: proto::LiftedVeto::Overload.into(),
        ..proto::Trace::default()
    });
    answer
}

#[tokio::test(start_paused = true)]
async fn a_controller_overload_fallback_reaches_the_host_only_when_accepted() {
    let cases = [
        (2, None, LiftedVeto::Overload),
        (1, Some(GivenUp::NoTargetHeld), LiftedVeto::None),
    ];
    for leased in [true, false] {
        for (targets, expected_reason, expected_veto) in cases {
            let mut peer = Peer::new(1);
            peer.read_hello().await;
            let host = Host::new(2, &peer);
            let mut answer = overload_fallback(pick_of(&host.rows[..targets]));
            if let (false, Answer::Decision(pick)) = (leased, &mut answer) {
                pick.leases.clear();
            }
            let lifted = Cell::default();
            let request = PlaceRequest {
                lifted_veto_kept: Some(&lifted),
                ..host.request()
            };
            let (_, asked) = host.asked(&mut peer, &request, answer).await;
            host.workers[0].set_status(WorkerStatus::NotReady);
            let (placed, gave_up) = asked.place_saying(&request);
            assert_eq!(gave_up, expected_reason);
            let placement = placed.expect("a placement");
            assert_eq!(placement.id(), worker_id(host.workers[1].as_ref()));
            assert_eq!(
                lifted.get(),
                expected_veto,
                "leased={leased}, targets={targets}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_later_decode_reports_only_a_new_accepted_overload_fallback() {
    for (initial, accept) in [(false, true), (true, true), (false, false)] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 1, 0, &peer);
        let host = &pair.host;
        let lifted = Cell::default();
        let request = PlaceRequest {
            lifted_veto_kept: Some(&lifted),
            ..again(&pair)
        };
        let first = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let first = if initial {
            overload_fallback(first)
        } else {
            first
        };
        let (_, asked) = host.asked(&mut peer, &request, first).await;
        let mut placement = asked.place(&request).expect("a pair");
        assert_eq!(lifted.take() == LiftedVeto::Overload, initial);
        placement.sent(Side::Prefill);
        assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let second = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
        let (_, asked) = host
            .answered(&mut peer, ask, overload_fallback(second), None)
            .await;
        if !accept {
            pair.workers(0).1.set_status(WorkerStatus::NotReady);
        }
        assert_eq!(placement.decode_placed(asked, &request).is_ok(), accept);
        assert_eq!(lifted.get() == LiftedVeto::Overload, accept && !initial);
    }
}

/// The length in microseconds of the veto of the breaker's kind the link
/// says next, under the record `row`: no other frame comes ahead of it.
async fn veto_said(peer: &mut Peer, row: WorkerId) -> u32 {
    let Frame::Veto(said) = report(peer).await else {
        panic!("a veto comes first");
    };
    let breaker = proto::gateway_veto::Kind::Breaker;
    let stated = (said.worker_id, said.kind(), said.clear);
    assert_eq!(stated, (row.0, breaker, false));
    said.for_micros
}

/// What is left of a breaker's open window of 30 seconds, read within a
/// second of its opening, in the microseconds a veto of it states.
const WINDOW_LEFT: std::ops::RangeInclusive<u32> = 29_000_001..=30_000_000;

/// A target passed over for the host's own circuit breaker says the host's
/// veto of its worker, where the host turned the saying on. A link that
/// was not told says nothing. Told, it says one frame of the breaker's
/// kind under the target's record, for what is left of the breaker's open
/// window, ahead of the dispatch of the target taken. Each later answer
/// that names the worker inside that window is passed over with nothing
/// said: one frame a window.
#[tokio::test(start_paused = true)]
async fn a_target_its_breaker_refuses_says_the_hosts_veto_once_a_window() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    trip(&host.workers[0]);
    for (turn, id) in ["\u{1}", "\u{2}", "\u{3}", "\u{4}"].into_iter().enumerate() {
        // The first answer finds a link that was not told.
        if turn == 1 {
            host.link.say_breaker_vetoes();
        }
        let stated = || PlaceRequest {
            request_id: Some(id),
            ..host.request()
        };
        let told = pick_of(&[host.rows[0], host.rows[1]]);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if turn == 1 {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: turn {turn}");
        };
        assert_eq!(sent.target_index, 1);
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        let Frame::Completed(_) = report(&mut peer).await else {
            panic!("the end");
        };
    }
    assert!(silent(&mut peer));
}

/// A target passed over for another cause says no veto: one that is not
/// ready by its status and one whose object left the list, each with its
/// breaker open, and one the route's rule refuses.
#[tokio::test(start_paused = true)]
async fn a_target_passed_over_for_another_cause_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    host.link.say_breaker_vetoes();
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

    // The first worker turned not ready with its breaker open, and the
    // second left the list with its breaker open.
    trip(&host.workers[0]);
    host.workers[0].set_status(WorkerStatus::NotReady);
    trip(&host.workers[1]);
    let stay = [0, 2, 3].map(|at| Arc::clone(&host.workers[at]));
    let now = PublishedList::new(stay.into_iter().collect());
    let admits = |worker: &dyn Worker| worker.url() != host.workers[2].url();
    let again = PlaceRequest {
        request_id: Some(ID),
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let mut placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[3]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 3);
}

/// A pair's side says the host's veto as a single request's worker does:
/// a prefill its own breaker refuses, then the decode of the next target.
/// Each is one frame under its own record, and the third target is taken.
#[tokio::test(start_paused = true)]
async fn a_pairs_side_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    pair.host.link.say_breaker_vetoes();
    let stated = || PairHost::request(ID, pair.lists(&Open));
    trip(pair.workers(0).0);
    trip(pair.workers(1).1);
    let told = pairs_of(&[pair.rows(0), pair.rows(1), pair.rows(2)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated(), told).await;
    let mut placement = asked.place(&stated()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(2).0));
    for row in [pair.rows(0).0, pair.rows(1).1] {
        let left = veto_said(&mut peer, row).await;
        assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    }
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the prefill's dispatch, and no third veto");
    };
    assert_eq!(sent.target_index, 2);
}

/// A decode call's decode says the host's veto too: one its own breaker
/// refuses is passed over with one frame under its record, ahead of the
/// dispatch of the decode taken.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_decode_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    host.link.say_breaker_vetoes();
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let (prefill, refused, taken) = (pair.rows(0).0, pair.rows(2).1, pair.rows(1).1);
    let picked = [(prefill, refused), (prefill, taken)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    trip(pair.workers(2).1);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.decode_placed(asked, &request).expect("a decode");
    let left = veto_said(&mut peer, refused).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch, and no second veto");
    };
    assert_eq!(sent.target_index, 1);
}

/// An encoder its own breaker refuses says the host's veto too, under its
/// own record. Behind it no target is taken: the veto is said ahead of the
/// release that gives the answer up.
#[tokio::test(start_paused = true)]
async fn an_encoder_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    host.link.say_breaker_vetoes();
    let encoders = pair.encoders.lent();
    let three = EncodeLists::of(pair.lists(&Open), encoders, &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let (held, refused) = (pair.encoder(0).0, pair.encoder(1).0);
    trip(pair.encoder(1).1);
    let beside = Some(placed_on(&[held, refused], false));
    let told = pairs_of(&[pair.rows(1)]);
    let (_, asked) = host.asked_beside(&mut peer, &stated, told, beside).await;
    let _own = asked.place(&stated);
    let left = veto_said(&mut peer, refused).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let given_up = released_whole(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_up);
}

/// The release of the answer's lease that follows a placement of the
/// host's own engine, or its refusal, behind an answer none of whose
/// targets held: no veto was said ahead of it.
async fn given_up_with_no_veto(peer: &mut Peer) {
    assert_eq!(report(peer).await, released(Reason::CommitFailed));
}

/// A worker its breaker refuses says no veto where no other worker of its
/// list is ready by its status. The controller would be left nothing to
/// answer, and its shed would be the request's answer. So the target is
/// passed over with nothing said, and the host's own engine is asked, as
/// with no veto: it finds no worker either.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_others_status_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    for other in &host.workers[1..] {
        other.set_status(WorkerStatus::NotReady);
    }
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let own = asked.place(&host.request());
    assert!(own.is_err(), "no worker of the list can be sent to");
    given_up_with_no_veto(&mut peer).await;
    assert!(silent(&mut peer));
}

/// A worker its breaker refuses says no veto where the one other worker
/// of its list bears this link's veto already. The first worker's veto is
/// said: the second stands. Then the second worker's breaker opens inside
/// that window, and the first one's lets requests through again. The
/// second is passed over with nothing said, and the answer's next target
/// takes the request: the first worker, which the controller of this case
/// still names.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_links_own_veto_says_no_veto() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let first = || PlaceRequest {
        request_id: Some("\u{1}"),
        ..host.request()
    };
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &first(), told).await;
    let mut placement = asked.place(&first()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch");
    };

    host.workers[0].reset_circuit_breaker();
    trip(&host.workers[1]);
    let second = || PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1], host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &second(), told).await;
    let mut placement = asked.place(&second()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[0]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A second model the first worker of a case's host names beside
/// [`MODEL`]: no other worker of the host serves it.
const SECOND_MODEL: &str = "second-model";

/// A worker of two models says no veto where it stands alone in one of
/// them. Its request's own list holds another worker, and the holder's
/// registry lists it alone under its second model: a veto would leave the
/// controller nothing to answer a request of that model. A worker of two
/// models that stands beside another in both says its veto.
#[tokio::test(start_paused = true)]
async fn a_worker_of_two_models_alone_in_one_says_no_veto() {
    for (beside, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        // The first worker names both models, and so does the second
        // where the case stands it beside the first.
        let models = |at: usize| {
            let mut named = vec![MODEL.to_owned()];
            if at == 0 || (at == 1 && beside) {
                named.push(SECOND_MODEL.to_owned());
            }
            named
        };
        let host = Host::serving(preset("round_robin"), 3, &peer, models);
        let alone = host.objects.registry().get_by_model(SECOND_MODEL);
        assert_eq!(alone.len(), if beside { 2 } else { 1 });
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if beside {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: beside {beside}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A worker its breaker refuses says no veto where the one other worker
/// of its list bears the host's own veto of the other kind. A worker is
/// vetoed for the gateway while one kind stands, so the controller holds
/// that worker back too, and a breaker's veto beside it would leave the
/// host none. Nothing is said, and the answer's next target takes the
/// request: the case's controller still names it.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_hosts_veto_of_another_kind_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    let liveness = proto::gateway_veto::Kind::Liveness;
    let minute = Duration::from_secs(60);
    host.link
        .veto(host.rows[1], liveness, minute)
        .expect("the host's own veto");
    let Frame::Veto(own) = report(&mut peer).await else {
        panic!("the host's own veto comes first");
    };
    assert_eq!((own.worker_id, own.kind()), (host.rows[1].0, liveness));
    trip(&host.workers[0]);
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto of the breaker's kind ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A worker its breaker refuses says its veto only beside a worker this
/// host dials. The host follows every row of its models, another
/// gateway's host-local worker among them, and holds that worker's object
/// ready by its status. The controller answers this host no such worker,
/// so a veto beside it alone would leave the host none: nothing is said.
/// Beside a host-local worker of this host's own the veto is said. The
/// case's answer names both workers, to show what is said behind the
/// first: a controller names the second to the gateway that dials it.
#[tokio::test(start_paused = true)]
async fn a_worker_beside_one_another_gateway_alone_dials_says_no_veto() {
    for (own, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the welcome echoes a subject");
        let dials = if own { here } else { GatewayId(here.0 ^ 1) };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(dials)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if own {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: own {own}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A redial under another name that fails leaves the guard the key of
/// the session that stands. The host is in session under one name, and
/// its redial under another reaches a listener that answers nothing. The
/// one worker beside the refused one is a host-local worker of that other
/// name. The controller answers this host no such worker, so a veto
/// beside it alone would leave the host none: nothing is said.
#[tokio::test(start_paused = true)]
async fn a_redial_that_fails_under_another_name_says_no_veto_beside_one_that_name_dials() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let here = peer.link.gateway().expect("the welcome echoes a subject");
    let other = "another-gateway";
    let dials = gateway_id(other);
    assert_ne!(dials, here, "two names, two keys");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{address}"));
    let dialed = peer.link.redial(endpoint.expect("a URI"), other).await;
    assert!(matches!(dialed, Err(Error::NoAnswer { .. })), "{dialed:?}");
    assert!(peer.link.stands(), "a dial that failed lets no session go");
    assert_eq!(
        peer.link.gateway(),
        Some(here),
        "the standing session's key"
    );
    let reach = |at: usize| match at {
        1 => (WireModes::HTTP, Reachability::Gateway(dials)),
        _ => (WireModes::HTTP, Reachability::Any),
    };
    let models = |_| vec![MODEL.to_owned()];
    let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A redial that is welcomed under another name moves the key the guard
/// reads: the welcome that stands echoes the other subject. Beside a
/// host-local worker of the first name nothing is said, and beside one of
/// the name the session stands under the veto is said.
#[tokio::test(start_paused = true)]
async fn a_redial_welcomed_under_another_name_says_its_veto_beside_one_that_name_dials() {
    let other = "another-gateway";
    for (theirs, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let first = peer.link.gateway().expect("the first session's subject");
        drop(peer.redial_as(1, Some(other)));
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the next session's subject");
        assert_eq!(here, gateway_id(other));
        assert_ne!(here, first, "two names, two keys");
        let dials = if theirs { here } else { first };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(dials)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if theirs {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: theirs {theirs}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// An answer placed while the link's next session waits for its welcome
/// says no veto. The host is in session under one name when its answer
/// comes, and the worker beside the refused one is a host-local worker of
/// that name: placed under that session, the answer says the veto. Placed
/// while the link is dialed again, it says nothing. The next session is
/// seated, and the welcome that names its gateway has not come: it can
/// name one that does not dial that worker. That session sends its hello
/// alone, and the link bears no veto.
#[tokio::test(start_paused = true)]
async fn an_answer_placed_ahead_of_the_next_welcome_says_no_veto() {
    for (redialed, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the welcome echoes a subject");
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(here)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        if !redialed {
            let mut placement = asked.place(&stated()).expect("a placement");
            assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
            placement.sent(Side::Single);
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
            continue;
        }
        let place = || asked.place(&stated());
        let (placed, sent) = Peer::ahead_of_a_welcome(&host.link, place);
        let placement = placed.expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        let [hello] = sent.as_slice() else {
            panic!("the hello alone: {sent:?}");
        };
        assert!(matches!(hello.frame, Some(Frame::Hello(_))));
        assert!(!host.link.vetoed(host.rows[0]), "the link bears no veto");
    }
}

/// A link whose welcome echoes no subject is no gateway the guard can
/// name. Beside a host-local worker nothing is said, whichever gateway
/// its row names: the guard leans on no row that names a gateway. Beside
/// a worker every gateway reaches the veto is said, as under a welcome
/// that echoes a subject.
#[tokio::test(start_paused = true)]
async fn a_welcome_that_echoes_no_subject_says_no_veto_beside_one_a_gateway_alone_dials() {
    for (named, turn) in [(true, "\u{1}"), (false, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let first = peer.link.gateway().expect("the first session's subject");
        drop(peer.redial_as(1, None));
        peer.read_hello().await;
        assert_eq!(peer.link.gateway(), None, "the welcome echoes no subject");
        let from = if named {
            Reachability::Gateway(first)
        } else {
            Reachability::Any
        };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, from),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if !named {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: named {named}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A worker its breaker refuses says its veto only beside a worker that
/// states every wire it states. A frame that states one wire takes the
/// workers that state it. So beside a worker of fewer wires a veto would
/// leave the frames of the missing wire no worker: nothing is said.
/// Beside a worker of the same wires, or of more, the veto is said. A
/// worker that states no wire is taken by the frames that state none,
/// which take whomever the host dials: its veto is said beside any
/// worker the host dials, one of no wire among them.
#[tokio::test(start_paused = true)]
async fn a_worker_beside_one_of_fewer_wires_says_no_veto() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let all = both.union(WireModes::ZMQ);
    let none = WireModes::NONE;
    let turns = [
        (both, WireModes::HTTP, false, "\u{1}"),
        (both, both, true, "\u{2}"),
        (both, all, true, "\u{3}"),
        (none, WireModes::HTTP, true, "\u{4}"),
        (none, none, true, "\u{5}"),
    ];
    for (refused, beside, said, turn) in turns {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let reach = |at: usize| match at {
            0 => (refused, Reachability::Any),
            _ => (beside, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if said {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: {refused:?} beside {beside:?}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}
