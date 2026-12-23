use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, worker::WorkerType};

use super::*;
use crate::{
    document::spec::Pairing,
    engine::{LiftedVeto, Role},
};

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

async fn veto_said(peer: &mut Peer, row: WorkerId) -> u32 {
    let Frame::Veto(said) = report(peer).await else {
        panic!("a veto comes first");
    };
    let breaker = proto::gateway_veto::Kind::Breaker;
    let stated = (said.worker_id, said.kind(), said.clear);
    assert_eq!(stated, (row.0, breaker, false));
    said.for_micros
}

/// What is left of the default breaker's open window, read within a second of
/// its opening, in the microseconds a veto of it states.
const WINDOW_MICROS: u32 = {
    let micros = CircuitBreakerConfig::DEFAULT.timeout_duration.as_micros();
    assert!(micros <= u32::MAX as u128 && micros >= 1_000_000);
    micros as u32
};
const WINDOW_LEFT: std::ops::RangeInclusive<u32> = (WINDOW_MICROS - 999_999)..=WINDOW_MICROS;

#[tokio::test(start_paused = true)]
async fn a_target_its_breaker_refuses_says_the_hosts_veto_once_a_window() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    trip(&host.workers[0]);
    for (turn, id) in ["\u{1}", "\u{2}", "\u{3}", "\u{4}"].into_iter().enumerate() {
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

#[tokio::test(start_paused = true)]
async fn a_target_passed_over_for_another_cause_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    host.link.say_breaker_vetoes();
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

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

async fn given_up_with_no_veto(peer: &mut Peer) {
    assert_eq!(report(peer).await, released(Reason::CommitFailed));
}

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

const SECOND_MODEL: &str = "second-model";

#[tokio::test(start_paused = true)]
async fn a_worker_of_two_models_alone_in_one_says_no_veto() {
    for (beside, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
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

#[tokio::test(start_paused = true)]
async fn a_large_pool_checks_peer_eligibility_in_constant_steps_when_standing_peer_is_last_or_absent(
) {
    use crate::engine::in_process::place::asked::take_stands_beside_probes;

    const POOL: usize = 256;
    const BOUND: usize = 16;

    // 1. Only standing peer is last or absent by health.
    for (last_ready, turn) in [(true, "\u{1}"), (false, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let host = Host::new(POOL, &peer);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        for other in &host.workers[1..POOL - 1] {
            other.set_status(WorkerStatus::NotReady);
        }
        if !last_ready {
            host.workers[POOL - 1].set_status(WorkerStatus::NotReady);
        }
        let generation = host.objects.registry().generation(MODEL);
        let lent = host.objects.lent(&generation, Role::Single);
        let stated = PlaceRequest {
            request_id: Some(turn),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told = pick_of(&[host.rows[0], host.rows[POOL - 1]]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let _ = take_stands_beside_probes();
        let placed = asked.place(&stated);
        let probes = take_stands_beside_probes();
        assert!(
            probes <= BOUND,
            "health last_ready={last_ready}: expected <= {BOUND} probes, got {probes}"
        );
        if last_ready {
            let mut placement = placed.expect("last worker stands");
            assert!(Arc::ptr_eq(&placement.worker, &host.workers[POOL - 1]));
            placement.sent(Side::Single);
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
            assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
            placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        } else {
            assert!(placed.is_err(), "no worker stands");
            given_up_with_no_veto(&mut peer).await;
        }
        assert!(silent(&mut peer));
    }

    // 2. Only standing peer is last or absent by wire-mode coverage.
    let both = WireModes::HTTP.union(WireModes::GRPC);
    for (last_covers, turn) in [(true, "\u{3}"), (false, "\u{4}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let reach = |at: usize| {
            let wires = if at == 0 || (last_covers && at == POOL - 1) {
                both
            } else {
                WireModes::HTTP
            };
            (wires, Reachability::Any)
        };
        let host = Host::reached(
            preset("round_robin"),
            POOL,
            &peer,
            |_| vec![MODEL.to_owned()],
            reach,
        );
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let generation = host.objects.registry().generation(MODEL);
        let lent = host.objects.lent(&generation, Role::Single);
        let stated = PlaceRequest {
            request_id: Some(turn),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told = pick_of(&[host.rows[0], host.rows[POOL - 1]]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let _ = take_stands_beside_probes();
        let mut placement = asked.place(&stated).expect("last worker healthy");
        let probes = take_stands_beside_probes();
        assert!(
            probes <= BOUND,
            "wires last_covers={last_covers}: expected <= {BOUND} probes, got {probes}"
        );
        placement.sent(Side::Single);
        if last_covers {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
        assert!(silent(&mut peer));
    }

    // 3. All middle peers vetoed on the link; only last peer unvetoed, then all vetoed, then expired.
    {
        use smg_worker::runtime::{take_peer_index_builds, take_peer_index_exclusion_touches};

        let mut peer = Peer::new(3);
        peer.read_hello().await;
        let host = Host::new(POOL, &peer);
        host.link.say_breaker_vetoes();
        let liveness = proto::gateway_veto::Kind::Liveness;
        for &row in &host.rows[1..POOL - 1] {
            let _ = take_peer_index_exclusion_touches();
            host.link
                .veto(row, liveness, Duration::from_secs(120))
                .expect("liveness veto");
            let touches = take_peer_index_exclusion_touches();
            assert!(
                touches <= 4,
                "liveness veto touched {touches} indexes (expected bounded O(1))"
            );
            assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
        }
        trip(&host.workers[0]);
        let generation = host.objects.registry().generation(MODEL);
        let lent = host.objects.lent(&generation, Role::Single);

        // 3a. All peers 1..POOL-1 vetoed, last peer free -> veto emitted in O(1).
        let stated = PlaceRequest {
            request_id: Some("\u{5}"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told = pick_of(&[host.rows[0], host.rows[POOL - 1]]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let _ = take_stands_beside_probes();
        let _ = take_peer_index_builds();
        let _ = take_peer_index_exclusion_touches();
        let mut placement = asked.place(&stated).expect("last worker stands");
        let probes = take_stands_beside_probes();
        let builds = take_peer_index_builds();
        let touches = take_peer_index_exclusion_touches();
        assert!(
            probes <= BOUND,
            "vetoed middle peers: expected <= {BOUND} probes, got {probes}"
        );
        assert_eq!(builds, 0, "vetoed middle peers: no lazy index build");
        assert!(
            touches <= 4,
            "vetoed middle peers: expected <= 4 exclusion touches, got {touches}"
        );
        placement.sent(Side::Single);
        let left = veto_said(&mut peer, host.rows[0]).await;
        assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

        // 3b. Now veto last peer too and trip it: every peer 0..POOL-1 is vetoed -> no veto.
        host.link
            .veto(host.rows[POOL - 1], liveness, Duration::from_secs(30))
            .expect("last peer veto");
        assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
        trip(&host.workers[POOL - 1]);
        let stated_all = PlaceRequest {
            request_id: Some("\u{6}"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told_all = pick_of(&[host.rows[POOL - 1], host.rows[1]]);
        let (_, asked_all) = host.asked(&mut peer, &stated_all, told_all).await;
        let _ = take_stands_beside_probes();
        let mut placement_all = asked_all.place(&stated_all).expect("worker 1 healthy");
        let probes_all = take_stands_beside_probes();
        assert!(
            probes_all <= BOUND,
            "all peers vetoed: expected <= {BOUND} probes, got {probes_all}"
        );
        placement_all.sent(Side::Single);
        assert!(
            matches!(report(&mut peer).await, Frame::Dispatched(_)),
            "no veto when every peer is vetoed"
        );
        placement_all.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

        // 3c. Advance past worker 0's 60s breaker veto (middle peers still vetoed for 59s):
        // expired veto on worker 0 is discovered in O(1) and allows vetoing last peer.
        tokio::time::advance(Duration::from_secs(61)).await;
        host.workers[0].reset_circuit_breaker();
        host.workers[POOL - 1].reset_circuit_breaker();
        trip(&host.workers[POOL - 1]);
        let stated_exp = PlaceRequest {
            request_id: Some("\u{7}"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told_exp = pick_of(&[host.rows[POOL - 1], host.rows[0]]);
        let (_, asked_exp) = host.asked(&mut peer, &stated_exp, told_exp).await;
        let _ = take_stands_beside_probes();
        let mut placement_exp = asked_exp.place(&stated_exp).expect("worker 0 stands");
        let probes_exp = take_stands_beside_probes();
        assert!(
            probes_exp <= BOUND,
            "expired peer veto: expected <= {BOUND} probes, got {probes_exp}"
        );
        placement_exp.sent(Side::Single);
        let left = veto_said(&mut peer, host.rows[POOL - 1]).await;
        assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
        placement_exp.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        assert!(silent(&mut peer));
    }
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_in_a_large_pool_checks_extra_models_in_constant_steps() {
    use crate::engine::in_process::place::asked::take_stands_beside_probes;

    const POOL: usize = 256;
    const BOUND: usize = 48;

    for (beside, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        // Worker 1 serves only MODEL (and stays Ready) so the primary list always passes and
        // `stands_beside` must inspect SECOND_MODEL where only the last worker may stand.
        let models = |at: usize| {
            let mut named = vec![MODEL.to_owned()];
            if at != 1 {
                named.push(SECOND_MODEL.to_owned());
            }
            named
        };
        let host = Host::serving(preset("round_robin"), POOL, &peer, models);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        for other in &host.workers[2..POOL - 1] {
            other.set_status(WorkerStatus::NotReady);
        }
        if !beside {
            host.workers[POOL - 1].set_status(WorkerStatus::NotReady);
        }
        let generation = host.objects.registry().generation(MODEL);
        let lent = host.objects.lent(&generation, Role::Single);
        let stated = PlaceRequest {
            request_id: Some(turn),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let told = pick_of(&[host.rows[0], host.rows[1]]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let _ = take_stands_beside_probes();
        let mut placement = asked.place(&stated).expect("worker 1 stands in MODEL");
        let probes = take_stands_beside_probes();
        assert!(
            probes <= BOUND,
            "extra model beside={beside}: expected <= {BOUND} probes, got {probes}"
        );
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if beside {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
        assert!(silent(&mut peer));
    }
}

#[tokio::test(start_paused = true)]
async fn a_full_window_pair_with_tripped_decode_checks_peer_eligibility_in_constant_steps() {
    use crate::engine::in_process::place::asked::take_stands_beside_probes;

    #[derive(Debug)]
    struct AllFull;
    impl PairAdmission for AllFull {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            false
        }
    }

    const POOL: usize = 128;
    const BOUND: usize = 16;

    for (last_ready, turn) in [(true, "\u{1}"), (false, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let host = Host::stating(paired(), 2 * POOL, &peer, |at, stated| {
            stated.role = if at < POOL {
                Role::Prefill
            } else {
                Role::Decode
            };
        });
        host.link.say_breaker_vetoes();
        trip(&host.workers[POOL]);
        for at in (POOL + 1)..(2 * POOL - 1) {
            host.workers[at].set_status(WorkerStatus::NotReady);
        }
        if !last_ready {
            host.workers[2 * POOL - 1].set_status(WorkerStatus::NotReady);
        }
        let generation = host.objects.registry().generation(MODEL);
        let prefills = host.objects.lent(&generation, Role::Prefill);
        let decodes = host.objects.lent(&generation, Role::Decode);
        let classes = host.objects.pair_classes(&generation, Pairing::Off);
        let lists = PairLists::of(prefills, decodes, classes, &AllFull);
        let stated = PairHost::request(turn, lists);
        let told = pairs_of(&[
            (host.rows[0], host.rows[POOL]),
            (host.rows[POOL - 1], host.rows[2 * POOL - 1]),
        ]);
        let (_, asked) = host.asked(&mut peer, &stated, told).await;
        let _ = take_stands_beside_probes();
        let placed = asked.place(&stated);
        let probes = take_stands_beside_probes();
        assert!(
            probes <= BOUND,
            "full-window pair decode veto last_ready={last_ready}: expected <= {BOUND} probes, got {probes}"
        );
        if last_ready {
            let mut placement = placed.expect("last pair kept when full");
            assert!(Arc::ptr_eq(&placement.worker, &host.workers[POOL - 1]));
            let left = veto_said(&mut peer, host.rows[POOL]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
            placement.sent(Side::Prefill);
            assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
            placement.sent(Side::Decode);
            assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
            placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
            placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        } else {
            assert!(placed.is_err(), "no decode stands");
            assert_eq!(
                report(&mut peer).await,
                released_whole(Reason::CommitFailed)
            );
        }
        assert!(silent(&mut peer));
    }
}

#[tokio::test(start_paused = true)]
async fn a_controller_encode_liveness_and_encoder_overload_lift_reach_the_host_together() {
    for encode_overload in [true, false] {
        let mut peer = Peer::new(4);
        peer.read_hello().await;
        let pair = PairHost::with_encoders(1, 1, &peer);
        let host = &pair.host;
        let lists = pair.lists(&Open);
        let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS], &[1]);
        let keys = [Identity::NONE];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let lifted = Cell::default();
        let request = PlaceRequest {
            request_id: Some(ID),
            encode: Some(items),
            lifted_veto_kept: Some(&lifted),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let mut told = pairs_of(&[pair.rows(0)]);
        let Answer::Decision(decision) = &mut told else {
            panic!("a pick is a decision");
        };
        decision.trace = Some(proto::Trace {
            lifted: proto::LiftedVeto::Liveness.into(),
            ..proto::Trace::default()
        });
        let mut beside = placed_on(&[pair.encoder(0).0], false);
        beside.overload_lifted = encode_overload;

        let (_, asked) = host
            .asked_beside(&mut peer, &request, told, Some(beside))
            .await;
        let placement = asked.place(&request).expect("a placement");
        assert_eq!(lifted.get(), LiftedVeto::Liveness);
        assert_eq!(placement.encoders.overload_lifted(), encode_overload);
        drop(placement);
    }
}

#[tokio::test(start_paused = true)]
async fn a_replaced_peer_not_yet_retired_from_registry_does_not_authorize_vetoing_last_worker() {
    use std::sync::mpsc;

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    let generation = host.objects.registry().generation(MODEL);
    let lent = host.objects.lent(&generation, Role::Single);
    let stated = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(
            MODEL,
            WorkerLists::Single(LentList::of(lent.workers, lent.cell)),
        )
    };

    let (objects, store) = (&host.objects, &host.store);
    let registry = objects.registry();
    let id = objects.object(host.rows[1]).expect("worker 1 object id");
    let stood = registry.get(&id).expect("worker 1 stands").revision();
    let key = "http://worker-1:8000".to_owned();
    let next_row = identity(&key, 2);
    let replacement = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 2,
        models: vec![SECOND_MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::HTTP,
        reachable_from: Reachability::Any,
        ..WorkerFacts::default()
    };

    trip(&host.workers[0]);
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;

    struct Release(Option<mpsc::Sender<()>>);
    impl Drop for Release {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    let (holds, held) = mpsc::channel();
    let (lets_go, let_go) = mpsc::channel();
    let (placed, gave_up) = thread::scope(|scope| {
        let hold = scope.spawn(move || {
            registry.apply_if_revision(&id, stood, |_| {
                holds.send(()).expect("signal held");
                let_go.recv().expect("wait release");
                ((), None)
            })
        });
        held.recv().expect("old object mutation lock held");
        let release = Release(Some(lets_go));
        let lay = scope.spawn(move || objects.upsert(store, replacement, Registrant::Control));
        let deadline = Instant::now() + PATIENCE;
        while objects.object(next_row).is_none() {
            assert!(
                Instant::now() < deadline,
                "upsert did not replace holder entry"
            );
            thread::yield_now();
        }
        // Old worker 1 has left `objects.held` while its registry replacement is still stalled
        // before `abort_background_tasks` runs; worker 0 is now the sole worker serving MODEL.
        let out = asked.place_saying(&stated);
        drop(release);
        assert!(hold.join().expect("hold ended").is_some());
        assert!(lay.join().expect("lay ended").is_some());
        out
    });
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let placement = placed.expect("local fallback places on the stale list's ready worker");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(
        report(&mut peer).await,
        released(Reason::CommitFailed),
        "replaced peer that left MODEL must not authorize vetoing last standing worker"
    );
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_with_a_missing_model_peer_index_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let models = |at: usize| match at {
        0 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        _ => vec![MODEL.to_owned()],
    };
    let host = Host::serving(preset("round_robin"), 2, &peer, models);
    host.link.say_breaker_vetoes();
    assert!(host
        .objects
        .registry()
        .drop_model_peer_index_for_test(SECOND_MODEL, WorkerType::Regular));
    trip(&host.workers[0]);
    let generation = host.objects.registry().generation(MODEL);
    let lent = host.objects.lent(&generation, Role::Single);
    let stated = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
    };
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let mut placement = asked.place(&stated).expect("worker 1 stands in MODEL");
    placement.sent(Side::Single);
    let next = report(&mut peer).await;
    assert!(
        matches!(next, Frame::Dispatched(_)),
        "missing SECOND_MODEL peer index must suppress veto, got {next:?}"
    );
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_published_list_without_summary_does_not_build_peer_index_during_veto() {
    use smg_worker::runtime::take_peer_index_builds;

    const POOL: usize = 64;
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(POOL, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let list = PublishedList::new(Arc::clone(&host.workers));
    let stated = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[POOL - 1]]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let _ = take_peer_index_builds();
    let mut placement = asked.place(&stated).expect("last worker stands");
    let builds = take_peer_index_builds();
    assert_eq!(
        builds, 0,
        "first veto on a PublishedList without summary must not lazily build PoolPeerIndex"
    );
    placement.sent(Side::Single);
    let _ = veto_said(&mut peer, host.rows[0]).await;
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn breaker_vetoes_touch_only_indexes_containing_affected_worker_and_skip_replay_on_placement()
{
    use smg_worker::runtime::take_peer_index_exclusion_touches;

    const POOL: usize = 256;
    const UNRELATED_MODELS: usize = 32;
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    // Workers 0..POOL serve MODEL; workers POOL..POOL+UNRELATED_MODELS each serve their own model.
    let models = |at: usize| {
        if at < POOL {
            vec![MODEL.to_owned()]
        } else {
            vec![format!("unrelated-model-{}", at - POOL)]
        }
    };
    let host = Host::serving(
        preset("round_robin"),
        POOL + UNRELATED_MODELS,
        &peer,
        models,
    );
    host.link.say_breaker_vetoes();
    // Keep unrelated pools' generations live alongside MODEL's so any broadcast scan shows up.
    let unrelated_gens: Vec<_> = (0..UNRELATED_MODELS)
        .map(|i| {
            host.objects
                .registry()
                .generation(&format!("unrelated-model-{i}"))
        })
        .collect();
    let liveness = proto::gateway_veto::Kind::Liveness;
    for &row in &host.rows[1..POOL - 1] {
        let _ = take_peer_index_exclusion_touches();
        host.link
            .veto(row, liveness, Duration::from_secs(120))
            .expect("liveness veto");
        let touches = take_peer_index_exclusion_touches();
        assert!(
            touches <= 4,
            "single worker liveness veto touched {touches} indexes (must stay bounded O(1))"
        );
        assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    }
    trip(&host.workers[0]);
    let generation = host.objects.registry().generation(MODEL);
    let lent = host.objects.lent(&generation, Role::Single);
    let stated = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
    };
    let told = pick_of(&[host.rows[0], host.rows[POOL - 1]]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let _ = take_peer_index_exclusion_touches();
    let mut placement = asked.place(&stated).expect("last worker stands");
    let placement_touches = take_peer_index_exclusion_touches();
    assert!(
        placement_touches <= 4,
        "first placement with 254 vetoes touched {placement_touches} exclusions (expected <= 4, no veto-table replay)"
    );
    placement.sent(Side::Single);
    let _ = veto_said(&mut peer, host.rows[0]).await;
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
    // A warm veto on one worker still touches only that worker's own indexes, never unrelated pools.
    let _ = take_peer_index_exclusion_touches();
    host.link
        .veto(host.rows[POOL], liveness, Duration::from_secs(60))
        .expect("unrelated worker veto");
    let warm_touches = take_peer_index_exclusion_touches();
    assert!(
        warm_touches <= 4,
        "warm veto touched {warm_touches} indexes across {UNRELATED_MODELS} unrelated pools"
    );
    assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    drop(unrelated_gens);
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_unbound_host_without_link_keeper_does_not_scan_or_bind_workers_during_veto() {
    use smg_worker::runtime::take_peer_index_exclusion_touches;

    const POOL: usize = 64;
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let rows: Vec<WorkerId> = (0..POOL)
        .map(|at| {
            let key = format!("http://unbound-worker-{at}:8000");
            let stated = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                wire_modes: WireModes::HTTP,
                reachable_from: Reachability::Any,
                ..WorkerFacts::default()
            };
            objects
                .upsert(&store, stated, Registrant::Control)
                .expect("the store takes the write")
                .id()
        })
        .collect();
    let workers: Arc<[Arc<dyn Worker>]> = rows
        .iter()
        .map(|row| {
            let id = objects.object(*row).expect("the row's object");
            let worker = objects.registry().get(&id).expect("it stands");
            worker.set_status(WorkerStatus::Ready);
            worker
        })
        .collect();
    let engine = hosted(preset("round_robin"));
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let liveness = proto::gateway_veto::Kind::Liveness;
    for &row in &rows[1..POOL - 1] {
        link.veto(row, liveness, Duration::from_secs(120))
            .expect("liveness veto");
        assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    }
    trip(&workers[0]);
    let generation = objects.registry().generation(MODEL);
    let lent = objects.lent(&generation, Role::Single);
    let stated = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
    };
    let told = pick_of(&[rows[0], rows[POOL - 1]]);
    let answers = async {
        let sent = peer.requests.next().await.expect("an ask went out");
        let [id] = sent.request_id[..] else {
            panic!("a case's request states an id of one byte");
        };
        peer.answer(id, link.term_floor(), told);
    };
    let asking = engine.place_asked(&link, &objects, &stated, WAIT);
    let ((), asked) = tokio::join!(answers, asking);
    let _ = take_peer_index_exclusion_touches();
    let mut placement = asked.place(&stated).expect("last worker stands");
    let touches = take_peer_index_exclusion_touches();
    assert_eq!(
        touches, 0,
        "unbound host must not scan workers or bind exclusions during placement"
    );
    assert_eq!(
        objects.peer_link_source(),
        0,
        "placement must not lazily bind Objects to Link"
    );
    placement.sent(Side::Single);
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_controller_later_decode_dedups_overload_against_encoder_overload_lift() {
    for encode_overload in [false, true] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 1, 1, &peer);
        let host = &pair.host;
        let lists = pair.lists(&Open);
        let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS], &[1]);
        let keys = [Identity::NONE];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let lifted = Cell::default();
        let request = PlaceRequest {
            request_id: Some(ID),
            encode: Some(items),
            decode_again: true,
            lifted_veto_kept: Some(&lifted),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let mut first = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let Answer::Decision(decision) = &mut first else {
            panic!("a pick is a decision");
        };
        decision.trace = Some(proto::Trace {
            lifted: proto::LiftedVeto::Liveness.into(),
            ..proto::Trace::default()
        });
        let mut beside = placed_on(&[pair.encoder(0).0], false);
        beside.overload_lifted = encode_overload;
        let (_, asked) = host
            .asked_beside(&mut peer, &request, first, Some(beside))
            .await;
        let mut placement = asked.place(&request).expect("an encode pair");
        assert_eq!(lifted.take(), LiftedVeto::Liveness);
        assert_eq!(placement.encoders.overload_lifted(), encode_overload);
        let Frame::Dispatched(encode_sent) = report(&mut peer).await else {
            panic!("the encode side's dispatch");
        };
        assert_eq!(
            (encode_sent.lease_id, encode_sent.side),
            (LEASE, i32::from(proto::Side::Encode))
        );
        placement.sent(Side::Prefill);
        let Frame::Dispatched(prefill_sent) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        assert_eq!(
            (prefill_sent.lease_id, prefill_sent.side),
            (LEASE, i32::from(proto::Side::Prefill))
        );

        let decode_request = PlaceRequest {
            request_id: Some(ID),
            decode_again: true,
            lifted_veto_kept: Some(&lifted),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair.lists(&Open)))
        };
        let ask = placement.decode_asked(&host.objects, &decode_request, WAIT);
        let second = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
        let (_, asked) = host
            .answered(&mut peer, ask, overload_fallback(second), None)
            .await;
        placement
            .decode_placed(asked, &decode_request)
            .expect("a decode");
        let want = if encode_overload {
            LiftedVeto::None
        } else {
            LiftedVeto::Overload
        };
        assert_eq!(lifted.get(), want, "encode_overload={encode_overload}");
    }
}
