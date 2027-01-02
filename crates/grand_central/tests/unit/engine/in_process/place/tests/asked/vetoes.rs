use std::collections::BTreeMap;

use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig, labels::SHADOW_LABEL, UNKNOWN_MODEL_ID,
};

use super::*;
use crate::{
    engine::{LiftedVeto, Role},
    service::proto::gateway_veto::Kind as VetoKind,
    store::WorkerPatch,
    worker_host::PEER_PROBES,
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

#[tokio::test(start_paused = true)]
async fn a_breaker_veto_peer_lookup_is_o1_in_a_large_pool() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let total = 256;
    let reach = |at: usize| {
        if at + 2 >= total {
            (both, Reachability::Any)
        } else {
            (WireModes::HTTP, Reachability::Any)
        }
    };
    let host = Host::reached(
        preset("round_robin"),
        total,
        &peer,
        |_| vec![MODEL.to_owned()],
        reach,
    );
    host.link.say_breaker_vetoes();
    let refused = total - 1;
    let standing = total - 2;
    trip(&host.workers[refused]);
    let told = pick_of(&[host.rows[refused], host.rows[standing]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&host.request()).expect("a placement");
    let probes = PEER_PROBES.take();
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[standing]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[refused]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        probes <= 32,
        "standing-peer lookup scanned {probes} workers in a {total}-worker pool"
    );
}

#[tokio::test(start_paused = true)]
async fn a_breaker_veto_peer_lookup_is_o1_in_a_multi_model_pool() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let total = 128;
    let models = ["m0", "m1", "m2", "m3"];
    let reach = |at: usize| {
        if at + 2 >= total {
            (both, Reachability::Any)
        } else {
            (WireModes::HTTP, Reachability::Any)
        }
    };
    let all_models = |_| models.iter().map(|m| (*m).to_owned()).collect();
    let host = Host::reached(preset("round_robin"), total, &peer, all_models, reach);
    host.link.say_breaker_vetoes();
    let refused = total - 1;
    let standing = total - 2;
    trip(&host.workers[refused]);
    let req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(models[2], WorkerLists::Single(host.list.lent()))
    };
    let told = pick_of(&[host.rows[refused], host.rows[standing]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req).expect("a placement");
    let probes = PEER_PROBES.take();
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[standing]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[refused]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        probes <= 64,
        "multi-model standing-peer lookup scanned {probes} workers across {}x{total}",
        models.len()
    );
}

#[tokio::test(start_paused = true)]
async fn a_sole_worker_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let (_, asked) = host
        .asked(&mut peer, &host.request(), pick_of(&host.rows))
        .await;
    PEER_PROBES.set(0);
    assert!(asked.place(&host.request()).is_err());
    assert_eq!(PEER_PROBES.take(), 0);
    given_up_with_no_veto(&mut peer).await;
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_two_worker_pool_with_an_unhealthy_or_vetoed_peer_says_no_veto() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    host.workers[1].set_status(WorkerStatus::NotReady);
    let req = |id| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (_, asked) = host
        .asked(&mut peer, &req("\u{1}"), pick_of(&host.rows))
        .await;
    assert!(asked.place(&req("\u{1}")).is_err());
    given_up_with_no_veto(&mut peer).await;

    host.workers[1].set_status(WorkerStatus::Ready);
    let liveness = VetoKind::Liveness;
    host.link
        .veto(host.rows[1], liveness, Duration::from_secs(60))
        .expect("liveness veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("liveness veto frame");
    };
    let (_, asked) = host
        .asked(&mut peer, &req("\u{2}"), pick_of(&host.rows))
        .await;
    let mut placement = asked.place(&req("\u{2}")).expect("fallback to peer");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch with no breaker veto while peer is vetoed");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("completed");
    };

    host.link
        .veto(host.rows[1], liveness, Duration::ZERO)
        .expect("lift liveness veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("liveness lift frame");
    };
    let (_, asked) = host
        .asked(&mut peer, &req("\u{3}"), pick_of(&host.rows))
        .await;
    let mut placement = asked.place(&req("\u{3}")).expect("placement");
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
}

#[tokio::test(start_paused = true)]
async fn a_large_pool_repairs_past_unhealthy_and_vetoed_cached_peers_in_o1() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(64, &peer);
    host.link.say_breaker_vetoes();
    host.workers[0].set_status(WorkerStatus::NotReady);
    host.workers[1].set_status(WorkerStatus::NotReady);
    let liveness = VetoKind::Liveness;
    for at in [2, 3] {
        host.link
            .veto(host.rows[at], liveness, Duration::from_secs(60))
            .expect("veto");
        let Frame::Veto(_) = report(&mut peer).await else {
            panic!("veto frame");
        };
    }

    trip(&host.workers[4]);
    let req = |id| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let told = pick_of(&[host.rows[4], host.rows[5]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{1}"), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req("\u{1}")).expect("placement");
    let first_probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[4]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("completed");
    };
    assert!(first_probes <= 32, "repair scanned {first_probes} workers");

    trip(&host.workers[5]);
    let told = pick_of(&[host.rows[5], host.rows[6]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{2}"), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req("\u{2}")).expect("placement");
    let second_probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[5]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        second_probes <= 4,
        "repaired cursor scanned {second_probes}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_large_pool_with_all_other_workers_unhealthy_stays_o1_with_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(256, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    for other in &host.workers[1..] {
        other.set_status(WorkerStatus::NotReady);
    }
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    PEER_PROBES.set(0);
    assert!(asked.place(&host.request()).is_err());
    let probes = PEER_PROBES.take();
    assert!(probes <= 32, "unhealthy pool scanned {probes} workers");
    given_up_with_no_veto(&mut peer).await;
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_generation_replacement_updates_peer_lookup_and_keeps_in_place_breaker_veto() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    let mut labels = BTreeMap::new();
    labels.insert("gen".to_owned(), "2".to_owned());
    let patch = WorkerPatch {
        labels: Some(labels),
        ..WorkerPatch::default()
    };
    let rev1 = host.objects.read_row(host.rows[1]).expect("row 1").revision;
    assert!(host
        .objects
        .patch(&host.store, host.rows[1], patch.clone(), rev1)
        .is_some());
    let new_w1 = host
        .objects
        .registry()
        .get(&host.objects.object(host.rows[1]).expect("id 1"))
        .expect("new w1");
    new_w1.set_status(WorkerStatus::Ready);

    trip(&host.workers[0]);
    let req_old = PlaceRequest {
        request_id: Some("\u{1}"),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &req_old, pick_of(&host.rows)).await;
    let mut placement = asked.place(&req_old).expect("previous peer holds");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("stale list holding replaced peer must emit no veto");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    let next_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&new_w1),
    ]));
    let req_new = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(next_list.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &req_new, pick_of(&host.rows)).await;
    let mut placement = asked.place(&req_new).expect("new generation peer");
    assert!(Arc::ptr_eq(&placement.worker, &new_w1));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    host.link
        .veto(host.rows[0], VetoKind::Breaker, Duration::ZERO)
        .expect("lift breaker veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("lift frame");
    };
    let rev0 = host.objects.read_row(host.rows[0]).expect("row 0").revision;
    assert!(host
        .objects
        .patch(&host.store, host.rows[0], patch, rev0)
        .is_some());
    let req_stale = PlaceRequest {
        request_id: Some("\u{3}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(next_list.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &req_stale, pick_of(&host.rows)).await;
    let mut placement = asked.place(&req_stale).expect("alternate holds");
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch after in-place replacement breaker veto");
    };
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_checks_peers_across_each_served_model() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let models = |at: usize| match at {
        0 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        1 => vec![MODEL.to_owned()],
        _ => vec![SECOND_MODEL.to_owned()],
    };
    let host = Host::serving(preset("round_robin"), 3, &peer, models);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    let req = |id| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    host.workers[2].set_status(WorkerStatus::NotReady);
    let (_, asked) = host.asked(&mut peer, &req("\u{1}"), told).await;
    let mut placement = asked.place(&req("\u{1}")).expect("placement");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("second model has no healthy peer so no veto");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("completed");
    };

    host.workers[2].set_status(WorkerStatus::Ready);
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{2}"), told).await;
    let mut placement = asked.place(&req("\u{2}")).expect("placement");
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
}

#[tokio::test(start_paused = true)]
async fn a_multi_bucket_vetoed_peer_does_not_corrupt_a_later_buckets_cursor() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let reach = |at: usize| {
        if at < 2 {
            (WireModes::HTTP, Reachability::Any)
        } else {
            (both, Reachability::Any)
        }
    };
    let host = Host::reached(
        preset("round_robin"),
        40,
        &peer,
        |_| vec![MODEL.to_owned()],
        reach,
    );
    host.link.say_breaker_vetoes();
    host.link
        .veto(host.rows[0], VetoKind::Liveness, Duration::from_secs(60))
        .expect("liveness veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("liveness veto frame");
    };
    for worker in &host.workers[2..22] {
        worker.set_status(WorkerStatus::NotReady);
    }
    trip(&host.workers[1]);

    let mut vetoed = false;
    for turn in ["\u{1}", "\u{2}", "\u{3}"] {
        let req = PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&[host.rows[1], host.rows[22]]);
        let (_, asked) = host.asked(&mut peer, &req, told).await;
        let mut placement = asked.place(&req).expect("alternate holds");
        placement.sent(Side::Single);
        match report(&mut peer).await {
            Frame::Veto(said) => {
                assert_eq!(
                    (said.worker_id, said.kind()),
                    (host.rows[1].0, VetoKind::Breaker)
                );
                vetoed = true;
                let Frame::Dispatched(_) = report(&mut peer).await else {
                    panic!("dispatch after veto");
                };
            }
            Frame::Dispatched(_) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        let Frame::Completed(_) = report(&mut peer).await else {
            panic!("completed");
        };
        if vetoed {
            break;
        }
    }
    assert!(
        vetoed,
        "later bucket cursor must advance past unhealthy peers without corruption"
    );
}

#[tokio::test(start_paused = true)]
async fn a_single_bucket_advances_past_a_vetoed_peer_followed_by_unhealthy_peers() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(64, &peer);
    host.link.say_breaker_vetoes();
    host.link
        .veto(host.rows[0], VetoKind::Liveness, Duration::from_secs(60))
        .expect("liveness veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("liveness veto frame");
    };
    for worker in &host.workers[1..=17] {
        worker.set_status(WorkerStatus::NotReady);
    }
    trip(&host.workers[63]);

    let mut vetoed = false;
    for turn in ["\u{1}", "\u{2}", "\u{3}"] {
        let req = PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&[host.rows[63], host.rows[18]]);
        let (_, asked) = host.asked(&mut peer, &req, told).await;
        let mut placement = asked.place(&req).expect("alternate holds");
        placement.sent(Side::Single);
        match report(&mut peer).await {
            Frame::Veto(said) => {
                assert_eq!(
                    (said.worker_id, said.kind()),
                    (host.rows[63].0, VetoKind::Breaker)
                );
                vetoed = true;
                let Frame::Dispatched(_) = report(&mut peer).await else {
                    panic!("dispatch after veto");
                };
            }
            Frame::Dispatched(_) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        let Frame::Completed(_) = report(&mut peer).await else {
            panic!("completed");
        };
        if vetoed {
            break;
        }
    }
    assert!(
        vetoed,
        "cursor must advance past a vetoed peer followed by 17 unhealthy peers"
    );
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_does_not_short_circuit_list_peers_on_a_vetoed_first_model_peer() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let models = |at: usize| match at {
        0 | 1 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        2 => vec![MODEL.to_owned()],
        _ => vec![SECOND_MODEL.to_owned()],
    };
    let host = Host::serving(preset("round_robin"), 4, &peer, models);
    host.link.say_breaker_vetoes();
    host.link
        .veto(host.rows[1], VetoKind::Liveness, Duration::from_secs(60))
        .expect("liveness veto");
    let Frame::Veto(_) = report(&mut peer).await else {
        panic!("liveness veto frame");
    };
    trip(&host.workers[0]);

    let m1_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[1]),
        Arc::clone(&host.workers[3]),
    ]));
    let req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(SECOND_MODEL, WorkerLists::Single(m1_list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[3]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    let mut placement = asked.place(&req).expect("m1 peer holds");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[3]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch after breaker veto");
    };
}

#[tokio::test(start_paused = true)]
async fn removing_and_rebucketing_workers_cleans_up_peer_index_buckets_in_o1() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(64, &peer);
    host.link.say_breaker_vetoes();
    for &row in &host.rows[..62] {
        let rev = host.objects.read_row(row).expect("standing row").revision;
        assert!(host.objects.remove(&host.store, row, rev).is_some());
    }
    let next_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[62]),
        Arc::clone(&host.workers[63]),
    ]));
    trip(&host.workers[63]);
    let req = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(next_list.lent()))
    };
    let told = pick_of(&[host.rows[63], host.rows[62]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req).expect("peer holds");
    let probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[63]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch");
    };
    assert!(
        probes <= 2,
        "removed workers left tombstones in peer bucket: {probes} probes"
    );

    let both = WireModes::HTTP.union(WireModes::GRPC);
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::reached(
        preset("round_robin"),
        32,
        &peer,
        |_| vec![MODEL.to_owned()],
        |_| (both, Reachability::Any),
    );
    host.link.say_breaker_vetoes();
    for at in 0..30 {
        let key = format!("http://worker-{at}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 2,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: WireModes::HTTP,
            reachable_from: Reachability::Any,
            ..WorkerFacts::default()
        };
        assert!(host
            .objects
            .upsert(&host.store, facts, Registrant::Control)
            .is_some());
    }
    let next_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[30]),
        Arc::clone(&host.workers[31]),
    ]));
    trip(&host.workers[31]);
    let req = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(next_list.lent()))
    };
    let told = pick_of(&[host.rows[31], host.rows[30]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req).expect("peer holds");
    let probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[31]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("dispatch");
    };
    assert!(
        probes <= 2,
        "rebucketed workers left tombstones in old wire bucket: {probes} probes"
    );
}

#[tokio::test(start_paused = true)]
async fn a_shadow_worker_cannot_authorize_a_breaker_veto_including_after_label_patches() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::stating(preset("round_robin"), 3, &peer, |at, stated| match at {
        0 => stated.models = vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        1 => stated.models = vec![MODEL.to_owned()],
        _ => {
            stated.models = vec![SECOND_MODEL.to_owned()];
            stated
                .labels
                .insert(SHADOW_LABEL.to_owned(), "canary".to_owned());
        }
    });
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[1]),
    ]));
    let req = |id| PlaceRequest {
        request_id: Some(id),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(a_list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{1}"), told).await;
    let mut placement = asked.place(&req("\u{1}")).expect("live A peer holds");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("shadow B worker must not authorize breaker veto on sole live B worker");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    let rev2 = host.objects.read_row(host.rows[2]).expect("row 2").revision;
    let unshadow = WorkerPatch {
        labels: Some(BTreeMap::new()),
        ..WorkerPatch::default()
    };
    assert!(host
        .objects
        .patch(&host.store, host.rows[2], unshadow, rev2)
        .is_some());
    let live_w2 = host
        .objects
        .registry()
        .get(&host.objects.object(host.rows[2]).expect("id 2"))
        .expect("live w2");
    live_w2.set_status(WorkerStatus::Ready);

    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{2}"), told).await;
    let mut placement = asked.place(&req("\u{2}")).expect("live A peer holds");
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    host.link
        .veto(host.rows[0], VetoKind::Breaker, Duration::ZERO)
        .expect("lift breaker veto");
    assert!(matches!(report(&mut peer).await, Frame::Veto(_)));

    let rev2 = host.objects.read_row(host.rows[2]).expect("row 2").revision;
    let mut shadow_labels = BTreeMap::new();
    shadow_labels.insert(SHADOW_LABEL.to_owned(), "canary".to_owned());
    let reshadow = WorkerPatch {
        labels: Some(shadow_labels),
        ..WorkerPatch::default()
    };
    assert!(host
        .objects
        .patch(&host.store, host.rows[2], reshadow, rev2)
        .is_some());
    let shadow_w2 = host
        .objects
        .registry()
        .get(&host.objects.object(host.rows[2]).expect("id 2"))
        .expect("shadow w2");
    shadow_w2.set_status(WorkerStatus::Ready);

    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &req("\u{3}"), told).await;
    let mut placement = asked.place(&req("\u{3}")).expect("live A peer holds");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("re-shadowed B worker must not authorize breaker veto");
    };
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn shared_model_and_list_scans_never_livelock_a_secondary_model_peer() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::serving(preset("round_robin"), 21, &peer, |at| match at {
        0 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        1..=19 => vec![SECOND_MODEL.to_owned()],
        _ => vec![MODEL.to_owned()],
    });
    host.link.say_breaker_vetoes();
    for worker in &host.workers[2..=19] {
        worker.set_status(WorkerStatus::NotReady);
    }
    trip(&host.workers[0]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[20]),
    ]));
    let mut vetoed = false;
    for turn in ["\u{1}", "\u{2}", "\u{3}"] {
        let req = PlaceRequest {
            request_id: Some(turn),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(a_list.lent()))
        };
        let told = pick_of(&[host.rows[0], host.rows[20]]);
        let (_, asked) = host.asked(&mut peer, &req, told).await;
        let mut placement = asked.place(&req).expect("A peer holds");
        placement.sent(Side::Single);
        match report(&mut peer).await {
            Frame::Veto(said) => {
                assert_eq!(
                    (said.worker_id, said.kind()),
                    (host.rows[0].0, VetoKind::Breaker)
                );
                vetoed = true;
                assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
            }
            Frame::Dispatched(_) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        if vetoed {
            break;
        }
    }
    assert!(
        vetoed,
        "B-only healthy peer at index 1 must authorize veto without cursor livelock"
    );
}

#[tokio::test(start_paused = true)]
async fn a_wildcard_request_finds_an_eligible_other_model_peer_past_sixteen_and_past_vetoed_peer() {
    let setup = |peer: &Peer, veto_first: bool| {
        let host = Host::serving(preset("round_robin"), 18, peer, |at| {
            if at == 16 {
                vec![SECOND_MODEL.to_owned()]
            } else {
                vec![MODEL.to_owned()]
            }
        });
        host.link.say_breaker_vetoes();
        for worker in &host.workers[1..16] {
            worker.set_status(WorkerStatus::NotReady);
        }
        host.workers[17].set_status(WorkerStatus::NotReady);
        if veto_first {
            host.workers[1].set_status(WorkerStatus::Ready);
        }
        trip(&host.workers[0]);
        host
    };

    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = setup(&peer, true);
    host.link
        .veto(host.rows[1], VetoKind::Liveness, Duration::from_secs(60))
        .expect("veto same-model peer");
    assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    let req = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(host.list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[16]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req).expect("other-model peer holds");
    let probes = PEER_PROBES.take();
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[16]));
    assert!(
        probes >= 16,
        "fresh cursor must hit vetoed W1 in pass 1 before repairing to W16: {probes} probes"
    );
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));

    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = setup(&peer, false);
    let req = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(host.list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[16]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    let mut placement = asked.place(&req).expect("other-model peer holds");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[16]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
}

#[tokio::test(start_paused = true)]
async fn a_model_reorder_between_passes_never_authorizes_a_veto_without_a_peer() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::serving(preset("round_robin"), 5, &peer, |at| match at {
        0 | 1 => vec![MODEL.to_owned()],
        2 | 3 => vec![SECOND_MODEL.to_owned()],
        _ => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
    });
    host.workers[2].set_status(WorkerStatus::NotReady);
    host.workers[3].set_status(WorkerStatus::NotReady);
    trip(&host.workers[4]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[4]),
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[1]),
    ]));
    let reordered = Cell::new(false);
    let beside = host.objects.standing_peers(
        (host.rows[4], host.workers[4].as_ref(), a_list.lent(), MODEL),
        GatewayId::LOCAL,
        |_| {
            if !reordered.replace(true) {
                let key = "http://worker-4:8000".to_owned();
                let facts = WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    incarnation: 1,
                    models: vec![SECOND_MODEL.to_owned(), MODEL.to_owned()],
                    dp_size: 1,
                    wire_modes: WireModes::HTTP,
                    reachable_from: Reachability::Any,
                    ..WorkerFacts::default()
                };
                assert!(host
                    .objects
                    .upsert(&host.store, facts, Registrant::Control)
                    .is_some());
            }
            false
        },
    );
    assert!(reordered.get(), "pass 1 must invoke veto check");
    assert_eq!(
        beside, None,
        "reordering [A, B] to [B, A] between passes must not authorize a veto without a B peer"
    );
}

#[tokio::test(start_paused = true)]
async fn repair_never_pins_bucket_cursors_to_vetoed_peers() {
    let third = "model-c";
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let host = Host::serving(preset("round_robin"), 22, &peer, |at| match at {
        0 | 2..=7 | 10..=18 => vec![SECOND_MODEL.to_owned(), third.to_owned()],
        1 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned(), third.to_owned()],
        8 | 19 => vec![SECOND_MODEL.to_owned()],
        9 | 20 => vec![third.to_owned()],
        _ => vec![MODEL.to_owned()],
    });
    host.link.say_breaker_vetoes();
    for at in (2..=7).chain([9]).chain(11..=19) {
        host.workers[at].set_status(WorkerStatus::NotReady);
    }
    for at in [0, 10] {
        host.link
            .veto(host.rows[at], VetoKind::Liveness, Duration::from_secs(60))
            .expect("veto");
        assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    }
    trip(&host.workers[1]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[1]),
        Arc::clone(&host.workers[21]),
    ]));
    let mut vetoed = false;
    for turn in ["\u{1}", "\u{2}", "\u{3}", "\u{4}"] {
        let req = PlaceRequest {
            request_id: Some(turn),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(a_list.lent()))
        };
        let told = pick_of(&[host.rows[1], host.rows[21]]);
        let (_, asked) = host.asked(&mut peer, &req, told).await;
        let mut placement = asked.place(&req).expect("A peer holds");
        placement.sent(Side::Single);
        match report(&mut peer).await {
            Frame::Veto(said) => {
                assert_eq!(
                    (said.worker_id, said.kind()),
                    (host.rows[1].0, VetoKind::Breaker)
                );
                vetoed = true;
                assert!(matches!(report(&mut peer).await, Frame::Dispatched(_)));
            }
            Frame::Dispatched(_) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        if vetoed {
            break;
        }
    }
    assert!(
        vetoed,
        "vetoed peers at 0 and 9 must not trap B and C cursors in a 0->9->0 cycle"
    );
}

#[tokio::test(start_paused = true)]
async fn wildcard_role_lists_never_interfere_with_each_others_peer_cursors() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::stating(preset("round_robin"), 72, &peer, |at, stated| {
        stated.role = if at < 28 { Role::Prefill } else { Role::Decode };
    });
    for at in 1..72 {
        if at != 19 && at != 28 {
            host.workers[at].set_status(WorkerStatus::NotReady);
        }
    }
    trip(&host.workers[0]);
    trip(&host.workers[28]);

    let prefill_list = PublishedList::new(Arc::from(&host.workers[..28]));
    let decode_list = PublishedList::new(Arc::from(&host.workers[28..]));
    let mut found = None;
    for _ in 0..6 {
        found = host.objects.standing_peers(
            (
                host.rows[0],
                host.workers[0].as_ref(),
                prefill_list.lent(),
                UNKNOWN_MODEL_ID,
            ),
            GatewayId::LOCAL,
            |_| false,
        );
        if found.is_some() {
            break;
        }
        assert_eq!(
            host.objects.standing_peers(
                (
                    host.rows[28],
                    host.workers[28].as_ref(),
                    decode_list.lent(),
                    UNKNOWN_MODEL_ID,
                ),
                GatewayId::LOCAL,
                |_| false,
            ),
            None
        );
    }
    assert_eq!(
        found,
        Some(vec![host.rows[19]]),
        "decode wildcard checks must not prevent prefill wildcard lookup from finding P19"
    );
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_with_distinct_vetoed_peers_repairs_linearly() {
    let mut peer = Peer::new(10);
    peer.read_hello().await;
    let secondary = 7usize;
    let total = 2 + 2 * secondary;
    let host = Host::serving(preset("round_robin"), total, &peer, |at| match at {
        0 => std::iter::once(MODEL.to_owned())
            .chain((0..secondary).map(|k| format!("sec-{k}")))
            .collect(),
        1 => vec![MODEL.to_owned()],
        n => vec![format!("sec-{}", (n - 2) / 2)],
    });
    host.link.say_breaker_vetoes();
    for k in 0..secondary {
        host.link
            .veto(
                host.rows[2 + 2 * k],
                VetoKind::Liveness,
                Duration::from_secs(60),
            )
            .expect("veto");
        assert!(matches!(report(&mut peer).await, Frame::Veto(_)));
    }
    trip(&host.workers[0]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[1]),
    ]));
    let req = PlaceRequest {
        request_id: Some("\u{1}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(a_list.lent()))
    };
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &req, told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&req).expect("A peer holds");
    let probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        probes <= 32,
        "repair across {secondary} models with distinct vetoed peers scanned {probes} candidates"
    );
}

#[tokio::test(start_paused = true)]
async fn a_multi_model_worker_peer_lookup_stays_linear_without_per_model_list_rescanning() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let secondary = 7usize;
    let host = Host::serving(preset("round_robin"), secondary + 1, &peer, |at| {
        if at == 0 {
            std::iter::once(MODEL.to_owned())
                .chain((0..secondary).map(|k| format!("sec-{k}")))
                .collect()
        } else {
            vec![MODEL.to_owned(), format!("sec-{}", at - 1)]
        }
    });
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&host.request()).expect("A peer holds");
    let probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        probes <= 16,
        "multi-model lookup scanned {probes} candidates for {} models",
        secondary + 1
    );
}

#[tokio::test(start_paused = true)]
async fn a_worker_registered_with_unknown_and_a_named_model_requires_a_named_peer_on_wildcard() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::serving(preset("round_robin"), 2, &peer, |at| {
        if at == 0 {
            vec![UNKNOWN_MODEL_ID.to_owned(), MODEL.to_owned()]
        } else {
            vec![SECOND_MODEL.to_owned()]
        }
    });
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    let req = |id, list| PlaceRequest {
        request_id: Some(id),
        ..PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(list))
    };
    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host
        .asked(&mut peer, &req("\u{1}", host.list.lent()), told)
        .await;
    let mut placement = asked
        .place(&req("\u{1}", host.list.lent()))
        .expect("B peer holds");
    placement.sent(Side::Single);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("wildcard refusal on [unknown, A] with only a B peer must not veto A's sole worker");
    };
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    let key = "http://worker-2:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        models: vec![UNKNOWN_MODEL_ID.to_owned(), MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::HTTP,
        reachable_from: Reachability::Any,
        ..WorkerFacts::default()
    };
    let Some(crate::store::MembershipChange::Registered { id: row2 }) =
        host.objects.upsert(&host.store, facts, Registrant::Control)
    else {
        panic!("upsert w2");
    };
    let w2 = host
        .objects
        .registry()
        .get(&host.objects.object(row2).expect("id 2"))
        .expect("w2");
    w2.set_status(WorkerStatus::Ready);

    let full_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[1]),
        Arc::clone(&w2),
    ]));
    let told = pick_of(&[host.rows[0], row2]);
    let (_, asked) = host
        .asked(&mut peer, &req("\u{2}", full_list.lent()), told)
        .await;
    let mut placement = asked
        .place(&req("\u{2}", full_list.lent()))
        .expect("twin holds");
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
}

#[tokio::test(start_paused = true)]
async fn winning_one_wire_bucket_leaves_other_wire_bucket_cursors_unchanged() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let third = "third-model";
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let models = |at: usize| match at {
        0 => vec![MODEL.to_owned(), SECOND_MODEL.to_owned()],
        1..=19 => vec![SECOND_MODEL.to_owned()],
        20 => vec![MODEL.to_owned()],
        21 => vec![SECOND_MODEL.to_owned(), third.to_owned()],
        _ => vec![SECOND_MODEL.to_owned()],
    };
    let reach = |at: usize| {
        if at <= 20 {
            (both, Reachability::Any)
        } else {
            (WireModes::HTTP, Reachability::Any)
        }
    };
    let host = Host::reached(preset("round_robin"), 23, &peer, models, reach);
    for at in (1..18).chain([19]) {
        host.workers[at].set_status(WorkerStatus::NotReady);
    }
    trip(&host.workers[0]);
    trip(&host.workers[21]);

    let a_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[0]),
        Arc::clone(&host.workers[20]),
    ]));
    let b_list = PublishedList::new(Arc::from([
        Arc::clone(&host.workers[21]),
        Arc::clone(&host.workers[22]),
    ]));

    let mut found = None;
    for _ in 0..4 {
        found = host.objects.standing_peers(
            (host.rows[0], host.workers[0].as_ref(), a_list.lent(), MODEL),
            GatewayId::LOCAL,
            |_| false,
        );
        if found.is_some() {
            break;
        }
        PEER_PROBES.set(0);
        assert_eq!(
            host.objects.standing_peers(
                (
                    host.rows[21],
                    host.workers[21].as_ref(),
                    b_list.lent(),
                    SECOND_MODEL
                ),
                GatewayId::LOCAL,
                |_| false,
            ),
            None
        );
        let probes = PEER_PROBES.take();
        assert!(
            probes >= 2,
            "intervening HTTP-only lookup must reach second-model bucket, not exit on third model first: {probes} probes"
        );
    }
    assert!(
        found
            .as_ref()
            .is_some_and(|ids| ids.contains(&host.rows[18])),
        "HTTP-only B+C checks must not reset dual-wire B cursor past eligible peer 18: {found:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_high_model_count_worker_stays_o1_via_full_set_twin_and_declines_unbounded_distinct_coverage(
) {
    let secondary = 64usize;
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::serving(preset("round_robin"), secondary + 1, &peer, |at| {
        if at == 0 {
            std::iter::once(MODEL.to_owned())
                .chain((0..secondary).map(|k| format!("sec-{k}")))
                .collect()
        } else {
            vec![MODEL.to_owned(), format!("sec-{}", at - 1)]
        }
    });
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);

    let told = pick_of(&[host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&host.request()).expect("A peer holds");
    let probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    assert!(
        probes <= 32,
        "unbounded distinct coverage across {secondary} models must stay O(1): {probes} probes"
    );
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("distinct coverage past model cap must decline veto rather than scanning O(N)");
    };

    let mut peer2 = Peer::new(1);
    peer2.read_hello().await;
    let full: Vec<String> = std::iter::once(MODEL.to_owned())
        .chain((0..secondary).map(|k| format!("sec-{k}")))
        .collect();
    let host2 = Host::serving(preset("round_robin"), secondary + 2, &peer2, |at| {
        if at <= 1 {
            full.clone()
        } else {
            vec![MODEL.to_owned(), format!("sec-{}", at - 2)]
        }
    });
    host2.link.say_breaker_vetoes();
    trip(&host2.workers[0]);

    let told = pick_of(&[host2.rows[0], host2.rows[1]]);
    let (_, asked) = host2.asked(&mut peer2, &host2.request(), told).await;
    PEER_PROBES.set(0);
    let mut placement = asked.place(&host2.request()).expect("twin holds");
    let twin_probes = PEER_PROBES.take();
    placement.sent(Side::Single);
    let left = veto_said(&mut peer2, host2.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    assert!(
        twin_probes <= 4,
        "full-set twin across {} models must validate in O(1): {twin_probes} probes",
        secondary + 1
    );
}
