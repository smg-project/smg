use std::{
    convert::Infallible,
    future::{ready, Ready},
    net::{Ipv4Addr, SocketAddr},
    sync::atomic::{AtomicBool, AtomicUsize},
    task::Wake,
};

use axum::{
    body::{Body, Bytes},
    extract::Request as HttpRequest,
    response::Response,
    Router,
};
use smg_worker::registry::WorkerRegistry;
use tokio::{net::TcpListener, sync::Notify, task::JoinSet};
use tokio_stream::{iter, pending};
use tonic::{
    server::{Grpc, StreamingService, UnaryService},
    service::Routes,
    transport::Server,
    Request, Streaming,
};

use super::*;
use crate::{
    document::{
        spec::{Admission, PolicySpec},
        AppliedSpec,
    },
    engine::{
        in_process::{InProcess, WorkerLists},
        view::fingerprint,
        PlaceRequest, PublishedList, Turn, Unplaced,
    },
    service::{
        proto::{worker_event, LeaderInfo, LeaderRequest, Turns, WorkerEvent, WorkerSnapshot},
        protocol::PRINCIPAL_ENTRY,
        worker_follower::{LinkKeeper, WorkerFollowerSettings},
    },
    stages::StageRegistry,
    store::MemoryStore,
    worker_host::{Members, Objects},
};

#[tokio::test]
async fn a_session_that_fails_to_open_takes_no_report_from_the_line() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));

    let failed = seated(&link);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_pending());
    link.queue_frame(gone(3));
    drop(failed);
    assert!(poll(pin!(link.closed())).is_ready());
    link.queue_frame(gone(9));

    drop(peer.redial(1));
    peer.read_hello().await;
    for lease in [7, 3, 9] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!(said.frame, Some(gone(lease)));
    }
    assert_eq!(link.frames_dropped(), 0);
}

#[tokio::test]
async fn a_session_whose_stream_is_gone_at_its_start_leaves_the_line_standing() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));
    link.queue_frame(gone(3));

    let seat = seated(&link);
    let (controller, session) = mpsc::unbounded_channel();
    let (request, _) = mpsc::unbounded_channel();
    let (decide, decisions) = mpsc::unbounded_channel();
    let readers = link
        .shared
        .start(
            seat.session(),
            welcome(1, GRACE),
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            vec![(request, UnboundedReceiverStream::new(decisions))],
            None,
        )
        .expect("the seated session starts");
    drop(seat);
    assert!(link.stands());
    link.queue_frame(gone(9));

    drop(peer.redial(1));
    Peer::readers_end(readers).await;
    drop((controller, decide));
    peer.read_hello().await;
    for lease in [7, 3, 9] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!(said.frame, Some(gone(lease)));
    }
    assert_eq!(link.frames_dropped(), 0);
}

#[tokio::test]
async fn a_session_that_stands_is_let_go_by_the_next_one() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut asked = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    link.queue_frame(gone(7));

    let mut closed = pin!(link.closed());
    assert!(poll(closed.as_mut()).is_pending());
    let mut first = peer.redial(1);
    within(closed).await;
    assert!(matches!(
        within(asked).await,
        Err(DecisionUnavailable::Ended)
    ));
    assert!(link.stands() && link.ended().is_none());
    assert_eq!(within(first.reports.next()).await, None);
    assert_eq!(within(first.requests.next()).await, None);
    Peer::readers_end(first.readers).await;
    peer.read_hello().await;
    link.queue_frame(gone(9));
    let said = within(peer.reports.next()).await.expect("a report");
    assert_eq!((said.seq, said.frame), (2, Some(gone(9))));

    // Redial stays visible as the cause until welcome. The dialed leader cannot lower the floor.
    let next = seated(&link);
    assert!(matches!(link.ended().as_deref(), Some(Error::Redialed)));
    assert_eq!(link.term_floor(), WELCOME_TERM);
    drop(next);
    assert!(!link.stands());
}

#[tokio::test]
async fn what_an_ended_session_left_behind_reaches_nothing_of_the_next() {
    let mut peer = Peer::patient(1);
    let link = peer.link.clone();
    let mut stale = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(stale.as_mut()).is_pending());
    let first = link.shared.state().session;
    peer.end_session().await;

    drop(peer.redial(1));
    let mut asked = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(again(1)));

    drop(stale);
    let late = |answer| DecideAnswer {
        request_id: vec![1],
        term: WELCOME_TERM,
        answer: Some(answer),
        encode: None,
    };
    let shared = &link.shared;
    shared.read_decide(first, late(decision(7, &[Side::Single])));
    let credit = decide_answer::Answer::Credit(Credit { window: 8 });
    shared.read_decide(first, late(credit));
    let above = ControllerFrame {
        term: WELCOME_TERM + 1,
        ..ControllerFrame::default()
    };
    shared.read_session(first, above);
    shared.end(shared.state(), first, Error::LinkEnded);
    assert!(link.stands() && link.ended().is_none());
    assert_eq!(link.term_floor(), WELCOME_TERM);
    assert!(poll(asked.as_mut()).is_pending());
    assert!(matches!(
        poll(Box::pin(link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::NoCredit))
    ));

    peer.answer(1, WELCOME_TERM, decision(8, &[Side::Single]));
    let (own, _) = within(asked).await.expect("the ask's own answer");
    assert_eq!(own.leases[0].id, 8);
}

#[tokio::test(start_paused = true)]
async fn two_dials_at_once_take_their_turns() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let peer = Peer::new(1);
    let link = peer.link.clone();
    let started = Instant::now();
    let (first, second) = tokio::join!(
        link.redial(endpoint.clone(), GATEWAY),
        link.redial(endpoint, GATEWAY)
    );
    // Concurrent timeouts would cost only one answer interval.
    assert!(matches!(first, Err(Error::NoAnswer { .. })), "{first:?}");
    assert!(matches!(second, Err(Error::NoAnswer { .. })), "{second:?}");
    assert_eq!(started.elapsed(), 2 * ANSWER_WAIT);
    assert!(link.stands());
}

#[test]
fn decide_streams_clamps_advertised_cap() {
    for (advertised, expected) in [(0, 1), (1, 1), (2, 2), (3, 3), (4, 4), (256, 4)] {
        let mut told = welcome(1, Duration::ZERO);
        told.max_decide_streams = advertised;
        assert_eq!(decide_streams(&told), expected, "cap {advertised}");
    }
    let print = fingerprint(b"req");
    assert_eq!(lane_of(print, 0), 0);
    assert_eq!(lane_of(print, 1), 0);
}

#[tokio::test]
async fn striped_decide_streams_distribute_spill_credit_and_end_together() {
    let link = Link::idle();
    let shared = &link.shared;
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (controller, session) = mpsc::unbounded_channel();
    let (seat, floor) = shared.seat(stub(Endpoint::from_static(NOWHERE)), LEADER_TERM, report);
    let number = seat.session();
    let first = shared.hello(GATEWAY, floor, 3);
    let _reports = Box::pin(shared.session_frames(number, first, reports));
    let mut told = welcome(16, Duration::ZERO);
    told.max_decide_streams = 256;
    shared.welcomed(number, WELCOME_TERM, Some(0), &[]);

    let mut req_streams = Vec::new();
    let mut answer_txs = Vec::new();
    let mut decides = Vec::new();
    for _ in 0..4 {
        let (req_tx, req_rx) = mpsc::unbounded_channel();
        let (ans_tx, ans_rx) = mpsc::unbounded_channel();
        req_streams.push(Box::pin(shared.decide_requests(number, req_rx)));
        answer_txs.push(ans_tx);
        decides.push((req_tx, UnboundedReceiverStream::new(ans_rx)));
    }
    let readers = shared
        .start(
            number,
            told,
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            decides,
            None,
        )
        .expect("striped session starts");
    assert_eq!(readers.len(), 5);
    drop(seat);

    let mut asks = Vec::new();
    for id in [1, 5, 2, 6, 3, 7, 4, 8u8] {
        let mut fut = Box::pin(link.ask(request(id), WAIT));
        assert!(poll(fut.as_mut()).is_pending(), "ask {id} queued");
        asks.push(fut);
    }

    let mut seen_per_lane = [0usize; 4];
    let mut lane_of_id = FxHashMap::default();
    for (lane, stream) in req_streams.iter_mut().enumerate() {
        while let Poll::Ready(Some(req)) = poll(pin!(stream.next())) {
            let id = req.request_id[0];
            let print = fingerprint(&[id]);
            let expected = usize::try_from(print % 4).expect("lane in range");
            assert_eq!(lane, lane_of(print, 4), "home lane for id {id}");
            assert_eq!(lane, expected, "fingerprint lane for id {id}");
            seen_per_lane[lane] += 1;
            lane_of_id.insert(id, lane);
        }
    }
    assert_eq!(lane_of_id.len(), 8);
    assert!(
        seen_per_lane.iter().filter(|&&count| count > 0).count() >= 2,
        "expected striping across multiple lanes before any spill: {seen_per_lane:?}"
    );

    for id in 9..=64u8 {
        let mut fut = Box::pin(link.ask(request(id), WAIT));
        assert!(poll(fut.as_mut()).is_pending(), "ask {id} queued");
        asks.push(fut);
    }
    assert!(matches!(
        link.ask(request(65), WAIT).await,
        Err(DecisionUnavailable::NoCredit)
    ));

    for (lane, stream) in req_streams.iter_mut().enumerate() {
        while let Poll::Ready(Some(req)) = poll(pin!(stream.next())) {
            seen_per_lane[lane] += 1;
            lane_of_id.insert(req.request_id[0], lane);
        }
    }
    assert_eq!(seen_per_lane, [16, 16, 16, 16]);
    assert_eq!(lane_of_id.len(), 64);

    answer_txs[2]
        .send(Ok(DecideAnswer {
            request_id: Vec::new(),
            term: WELCOME_TERM + 1,
            answer: Some(decide_answer::Answer::Credit(Credit { window: 1 })),
            encode: None,
        }))
        .expect("credit grant on lane 2");
    within(async {
        while link.term_floor() < WELCOME_TERM + 1 {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let spill_id = (65..=u8::MAX)
        .find(|&id| lane_of(fingerprint(&[id]), 4) == 3)
        .expect("an id whose home lane wraps onto lane 2");
    let mut spilled = Box::pin(link.ask(request(spill_id), WAIT));
    assert!(poll(spilled.as_mut()).is_pending());
    let routed = within(req_streams[2].next())
        .await
        .expect("spilled onto lane 2");
    assert_eq!(routed.request_id, [spill_id]);
    answer_txs[2]
        .send(Ok(DecideAnswer {
            request_id: vec![spill_id],
            term: WELCOME_TERM + 1,
            answer: Some(decision(99, &[Side::Single])),
            encode: None,
        }))
        .expect("answer on lane 2");
    let (dec, _) = within(spilled).await.expect("spilled ask answered");
    assert_eq!(dec.leases[0].id, 99);

    let last = answer_txs.pop().expect("lane 3 sender");
    closes(&link, || drop(last)).await;
    for fut in asks {
        assert!(matches!(within(fut).await, Err(DecisionUnavailable::Ended)));
    }
    Peer::readers_end(readers).await;
    drop(controller);
    drop(answer_txs);
}

#[tokio::test]
async fn is_current_session_tracks_seat_start_unseat_and_close() {
    let link = Link::idle();
    let shared = &link.shared;
    assert!(!shared.is_current_session(0));
    assert!(!shared.is_current_session(1));

    let seat = seated(&link);
    let first = seat.session();
    assert!(shared.is_current_session(first));
    drop(seat);
    assert!(!shared.is_current_session(first));

    let mut peer = Peer::new(1);
    let peer_shared = Arc::clone(&peer.link.shared);
    let active = peer_shared.state().session;
    assert!(peer_shared.is_current_session(active));
    assert!(!peer_shared.is_current_session(active + 1));
    peer.end_session().await;
    assert!(!peer_shared.is_current_session(active));

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let session = peer.link.shared.state().session;
    assert!(peer.link.shared.is_current_session(session));
    let mut buffered = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(buffered.as_mut()).is_pending());
    for _ in 0..FRAME_QUEUE {
        peer.link.queue_frame(gone(7));
    }
    let ended_at_close = Rc::new(Cell::new(None));
    let observed = Rc::clone(&ended_at_close);
    let mut requests = peer.requests;
    AT_THE_CLOSE.with(|at| {
        *at.borrow_mut() = Some(Box::new(move || {
            observed.set(Some(matches!(
                poll(pin!(requests.next())),
                Poll::Ready(None)
            )));
        }));
    });
    closes(&peer.link, || peer.link.queue_frame(gone(8))).await;
    assert_eq!(
        ended_at_close.get(),
        Some(true),
        "decide_requests ended before hand_back"
    );
    assert!(!peer.link.shared.is_current_session(session));
    assert!(matches!(
        within(buffered).await,
        Err(DecisionUnavailable::Ended)
    ));

    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let session = peer.link.shared.state().session;
    assert!(peer.link.shared.is_current_session(session));
    for _ in 0..FRAME_QUEUE {
        peer.link.queue_frame(gone(7));
    }
    closes(&peer.link, || peer.link.spec_ack(7, Ok(()))).await;
    assert!(!peer.link.shared.is_current_session(session));

    let mut peer = Peer::new(1);
    let old_session = peer.link.shared.state().session;
    let mut redialed_ask = Box::pin(peer.link.ask(request(2), WAIT));
    assert!(poll(redialed_ask.as_mut()).is_pending());
    let next_seat = seated(&peer.link);
    assert!(!peer.link.shared.is_current_session(old_session));
    assert!(peer.link.shared.is_current_session(next_seat.session()));
    assert!(matches!(
        poll(pin!(peer.requests.next())),
        Poll::Ready(None)
    ));
    assert!(matches!(
        within(redialed_ask).await,
        Err(DecisionUnavailable::Ended)
    ));
    drop(next_seat);
}

#[tokio::test(start_paused = true)]
async fn open_decides_opens_lanes_concurrently_under_one_deadline() {
    let started = Instant::now();
    let mut next_lane = 0usize;
    let opened = open_decides(4, ANSWER_WAIT, || {
        let lane = next_lane;
        next_lane += 1;
        async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            Ok(lane)
        }
    })
    .await
    .expect("four 3s opens finish inside one 5s deadline");
    assert_eq!(opened, vec![0, 1, 2, 3]);
    assert_eq!(started.elapsed(), Duration::from_secs(3));

    let started = Instant::now();
    let kept = Arc::new(());
    let mut next_lane = 0usize;
    let timed_out = open_decides(4, ANSWER_WAIT, || {
        let lane = next_lane;
        next_lane += 1;
        let hold = Arc::clone(&kept);
        async move {
            let delay = if lane == 3 {
                ANSWER_WAIT + Duration::from_secs(1)
            } else {
                Duration::from_secs(1)
            };
            tokio::time::sleep(delay).await;
            Ok(hold)
        }
    })
    .await;
    assert!(
        matches!(
            timed_out,
            Err(Error::NoAnswer {
                what: "the decide stream's open",
                wait,
            }) if wait == ANSWER_WAIT
        ),
        "{timed_out:?}"
    );
    assert_eq!(started.elapsed(), ANSWER_WAIT);
    assert_eq!(Arc::strong_count(&kept), 1);

    let started = Instant::now();
    let kept = Arc::new(());
    let mut next_lane = 0usize;
    let failed = open_decides(4, ANSWER_WAIT, || {
        let lane = next_lane;
        next_lane += 1;
        let hold = Arc::clone(&kept);
        async move {
            match lane {
                0 => Ok(hold),
                1 => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    Err(Status::unavailable("down").into())
                }
                _ => {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok(hold)
                }
            }
        }
    })
    .await;
    assert!(matches!(failed, Err(Error::Status(_))), "{failed:?}");
    assert_eq!(started.elapsed(), Duration::from_millis(100));
    assert_eq!(Arc::strong_count(&kept), 1);
}

fn holding_engine() -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let written = serde_json::json!({
        "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 7, "max": 7 },
            "queues": [{ "priority": 0, "size": 8, "timeout_ms": 5000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied =
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

#[tokio::test]
async fn striped_total_credit_has_room_and_file_waiter_for_credit_wake_waiters() {
    let link = Link::idle();
    let shared = &link.shared;
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (controller, session) = mpsc::unbounded_channel();
    let (seat, floor) = shared.seat(stub(Endpoint::from_static(NOWHERE)), LEADER_TERM, report);
    let number = seat.session();
    let first = shared.hello(GATEWAY, floor, 3);
    let _reports = Box::pin(shared.session_frames(number, first, reports));
    let mut told = welcome(0, Duration::ZERO);
    told.protocol = 3;
    told.max_decide_streams = 256;
    shared.welcomed(number, WELCOME_TERM, Some(0), &[]);

    let mut req_streams = Vec::new();
    let mut answer_txs = Vec::new();
    let mut decides = Vec::new();
    for _ in 0..4 {
        let (req_tx, req_rx) = mpsc::unbounded_channel();
        let (ans_tx, ans_rx) = mpsc::unbounded_channel();
        req_streams.push(Box::pin(shared.decide_requests(number, req_rx)));
        answer_txs.push(ans_tx);
        decides.push((req_tx, UnboundedReceiverStream::new(ans_rx)));
    }
    let readers = shared
        .start(
            number,
            told,
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            decides,
            None,
        )
        .expect("striped session starts");
    drop(seat);

    let total_credit = || shared.state().open.as_ref().expect("open").total_credit();
    assert_eq!(total_credit(), 0);

    let engine = holding_engine();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let list = PublishedList::new(Arc::from([]));
    let req = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..PlaceRequest::of("m", WorkerLists::Single(list.lent()))
    };
    let held_ticket = |res: Result<_, Unplaced>| match res {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected held ticket, got {other:?}"),
    };

    let mut tickets = Vec::new();
    for id in ["\u{1}", "\u{2}", "\u{3}"] {
        let request = req(id);
        let asked = engine.place_asked(&link, &objects, &request, WAIT).await;
        assert!(matches!(
            asked.unavailable(),
            Some(DecisionUnavailable::NoCredit)
        ));
        tickets.push(held_ticket(asked.place(&request)));
    }
    let raced_req = req("\u{4}");
    let raced_ask = engine.place_asked(&link, &objects, &raced_req, WAIT).await;
    assert!(matches!(
        raced_ask.unavailable(),
        Some(DecisionUnavailable::NoCredit)
    ));

    let [t1, t2, t3]: [_; 3] = tickets.try_into().expect("three roomless tickets");
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    assert!(poll(turn1.as_mut()).is_pending());
    assert!(poll(turn2.as_mut()).is_pending());
    assert!(poll(turn3.as_mut()).is_pending());
    assert_eq!(shared.state().roomless.len(), 3);

    let grant = |lane: usize, term: u64, window: u32| {
        answer_txs[lane]
            .send(Ok(DecideAnswer {
                request_id: Vec::new(),
                term,
                answer: Some(decide_answer::Answer::Credit(Credit { window })),
                encode: None,
            }))
            .expect("credit grant sent");
    };
    grant(0, WELCOME_TERM + 1, 1);
    within(async {
        while link.term_floor() < WELCOME_TERM + 1 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert_eq!(total_credit(), 1);
    assert_eq!(poll(turn1.as_mut()), Poll::Ready(Turn::Now));
    assert!(poll(turn2.as_mut()).is_pending());
    assert!(poll(turn3.as_mut()).is_pending());
    assert_eq!(shared.state().roomless.len(), 2);

    grant(2, WELCOME_TERM + 2, 1);
    within(async {
        while link.term_floor() < WELCOME_TERM + 2 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert_eq!(total_credit(), 2);
    assert_eq!(poll(turn2.as_mut()), Poll::Ready(Turn::Now));
    assert_eq!(poll(turn3.as_mut()), Poll::Ready(Turn::Now));
    assert!(shared.state().roomless.is_empty());

    let t4 = held_ticket(raced_ask.place(&raced_req));
    assert_eq!(poll(pin!(engine.turn(t4))), Poll::Ready(Turn::Now));
    assert!(shared.state().roomless.is_empty());

    drop(controller);
    drop(answer_txs);
    Peer::readers_end(readers).await;
    drop(req_streams);
}

#[tokio::test]
async fn read_session_turns_records_early_turns_and_closes_when_full() {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;

    link.shared.read_session(
        session,
        ControllerFrame {
            term: WELCOME_TERM,
            frame: Some(controller_frame::Frame::Turns(Turns { tickets: vec![77] })),
            ..ControllerFrame::default()
        },
    );
    assert!(
        link.shared.state().turned.iter().any(|(id, _)| *id == 77),
        "early turn recorded"
    );

    let overflow: Vec<u64> = (100..100 + u64::try_from(TURNS).expect("turns fits")).collect();
    link.shared.read_session(
        session,
        ControllerFrame {
            term: WELCOME_TERM,
            frame: Some(controller_frame::Frame::Turns(Turns { tickets: overflow })),
            ..ControllerFrame::default()
        },
    );
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(link.shared.state().turned.is_empty());
    assert!(!link.shared.is_current_session(session));
    peer.close_streams();
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn striped_early_turns_fit_aggregate_lane_window_across_two_frames() {
    let link = Link::idle();
    let shared = &link.shared;
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (controller, session) = mpsc::unbounded_channel();
    let (seat, floor) = shared.seat(stub(Endpoint::from_static(NOWHERE)), LEADER_TERM, report);
    let number = seat.session();
    let first = shared.hello(GATEWAY, floor, 3);
    let _reports = Box::pin(shared.session_frames(number, first, reports));
    let mut told = welcome(1_024, Duration::ZERO);
    told.protocol = 3;
    told.max_decide_streams = 256;
    shared.welcomed(number, WELCOME_TERM, Some(0), &[]);

    let mut req_streams = Vec::new();
    let mut answer_txs = Vec::new();
    let mut decides = Vec::new();
    for _ in 0..4 {
        let (req_tx, req_rx) = mpsc::unbounded_channel();
        let (ans_tx, ans_rx) = mpsc::unbounded_channel();
        req_streams.push(Box::pin(shared.decide_requests(number, req_rx)));
        answer_txs.push(ans_tx);
        decides.push((req_tx, UnboundedReceiverStream::new(ans_rx)));
    }
    let readers = shared
        .start(
            number,
            told,
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            decides,
            None,
        )
        .expect("striped session starts");
    drop(seat);

    {
        let mut state = shared.state();
        assert_eq!(state.turn_limit(), 4 * TURNS);
        let saved = Arc::clone(&state.welcome);
        state.welcome = Arc::new(Welcome {
            decide_window: 2_048,
            ..(*saved).clone()
        });
        assert_eq!(state.turn_limit(), 8_192);
        state.welcome = Arc::new(Welcome {
            decide_window: u32::MAX,
            ..(*saved).clone()
        });
        assert_eq!(state.turn_limit(), UNANSWERED);
        state.welcome = saved;
    }

    let engine = holding_engine();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let list = PublishedList::new(Arc::from([]));
    let pool: Vec<String> = (0..64).map(|n| format!("extra-{n}")).collect();
    let extra_reqs: Vec<(usize, PlaceRequest<'_>)> = (1..4)
        .map(|lane| {
            let id = pool
                .iter()
                .find(|id| lane_of(fingerprint(id.as_bytes()), 4) == lane)
                .expect("id hashes onto extra lane")
                .as_str();
            let req = PlaceRequest {
                request_id: Some(id),
                ..PlaceRequest::of("m", WorkerLists::Single(list.lent()))
            };
            (lane, req)
        })
        .collect();

    let mut pending_asks = Vec::new();
    for (lane, req) in &extra_reqs {
        let mut fut = Box::pin(engine.place_asked(&link, &objects, req, WAIT));
        assert!(poll(fut.as_mut()).is_pending());
        let sent = within(req_streams[*lane].next())
            .await
            .expect("extra lane received request");
        assert_eq!(sent.request_id, req.request_id.expect("id").as_bytes());
        pending_asks.push((*lane, sent.request_id, fut));
    }

    let send_turns = |term: u64, tickets: Vec<u64>| {
        controller
            .send(Ok(ControllerFrame {
                term,
                frame: Some(controller_frame::Frame::Turns(Turns { tickets })),
                ..ControllerFrame::default()
            }))
            .expect("turns frame sent");
    };
    let wait_term = |target: u64| {
        let link = link.clone();
        async move {
            within(async {
                while link.term_floor() < target {
                    tokio::task::yield_now().await;
                }
            })
            .await;
        }
    };

    send_turns(WELCOME_TERM + 1, (1..=1_024).collect());
    wait_term(WELCOME_TERM + 1).await;
    send_turns(WELCOME_TERM + 2, (1_025..=2_048).collect());
    wait_term(WELCOME_TERM + 2).await;

    assert!(link.stands());
    assert!(link.ended().is_none());
    assert_eq!(shared.state().turned.len(), 2_048);

    let extra_tickets = [1_025u64, 1_500, 2_048];
    for ((lane, request_id, _), ticket) in pending_asks.iter().zip(extra_tickets) {
        let queue = Queue {
            ticket,
            max_wait_micros: 5_000_000,
        };
        let answer = decide_answer::Answer::Decision(Decision {
            outcome: Some(decision::Outcome::Queue(queue)),
            ..Decision::default()
        });
        answer_txs[*lane]
            .send(Ok(DecideAnswer {
                request_id: request_id.clone(),
                term: WELCOME_TERM + 2,
                answer: Some(answer),
                encode: None,
            }))
            .expect("extra lane queue reply sent");
    }

    for (((_, _, fut), (_, req)), expected) in
        pending_asks.into_iter().zip(&extra_reqs).zip(extra_tickets)
    {
        let asked = within(fut).await;
        assert!(asked.unavailable().is_none());
        let Err(Unplaced::Held(ticket)) = asked.place(req) else {
            panic!("expected held ticket {expected}");
        };
        assert_eq!(ticket.id, expected);
        assert_eq!(poll(pin!(engine.turn(ticket))), Poll::Ready(Turn::Now));
    }
    assert_eq!(shared.state().turned.len(), 2_045);

    send_turns(WELCOME_TERM + 3, (2_049..=3_072).collect());
    wait_term(WELCOME_TERM + 3).await;
    send_turns(WELCOME_TERM + 4, (3_073..=4_099).collect());
    wait_term(WELCOME_TERM + 4).await;
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 4 * TURNS);

    send_turns(WELCOME_TERM + 5, vec![5_000]);
    within(link.closed()).await;
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(shared.state().turned.is_empty());
    assert!(!shared.is_current_session(number));

    drop(controller);
    drop(answer_txs);
    Peer::readers_end(readers).await;
    drop(req_streams);
}

#[derive(Clone)]
struct FixedLeader(LeaderInfo);

impl UnaryService<LeaderRequest> for FixedLeader {
    type Response = LeaderInfo;
    type Future = Ready<Result<tonic::Response<LeaderInfo>, Status>>;

    fn call(&mut self, _request: Request<LeaderRequest>) -> Self::Future {
        ready(Ok(tonic::Response::new(self.0.clone())))
    }
}

#[derive(Clone)]
struct EchoDecide {
    lane: u64,
}

impl StreamingService<DecideRequest> for EchoDecide {
    type Response = DecideAnswer;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<DecideAnswer, Status>> + Send>>;
    type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

    fn call(&mut self, request: Request<Streaming<DecideRequest>>) -> Self::Future {
        let lane = self.lane;
        let out = request.into_inner().map(move |item| {
            let req = item?;
            Ok(DecideAnswer {
                request_id: req.request_id,
                term: WELCOME_TERM,
                answer: Some(decision(lane, &[Side::Single])),
                encode: None,
            })
        });
        ready(Ok(tonic::Response::new(Box::pin(out))))
    }
}

fn grpc_open_stream<T: prost::Message>(msg: T) -> Response<Body> {
    let encoded = msg.encode_to_vec();
    let len = u32::try_from(encoded.len()).expect("short frame");
    let mut frame = Vec::with_capacity(5 + encoded.len());
    frame.push(0);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(&encoded);
    let body = Body::from_stream(iter([Ok::<_, Infallible>(Bytes::from(frame))]).chain(pending()));
    Response::builder()
        .header("content-type", "application/grpc")
        .body(body)
        .expect("grpc stream response")
}

#[derive(Clone)]
struct CaptureSession {
    welcome: ControllerFrame,
    frames: mpsc::UnboundedSender<GatewayFrame>,
}

impl StreamingService<GatewayFrame> for CaptureSession {
    type Response = ControllerFrame;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<ControllerFrame, Status>> + Send>>;
    type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

    fn call(&mut self, request: Request<Streaming<GatewayFrame>>) -> Self::Future {
        let frames = self.frames.clone();
        let drain = request.into_inner().filter_map(move |item| {
            if let Ok(frame) = item {
                let _ = frames.send(frame);
            }
            None
        });
        let out = iter([Ok(self.welcome.clone())]).chain(drain);
        ready(Ok(tonic::Response::new(Box::pin(out))))
    }
}

enum DialBehavior {
    Normal,
    Barrier {
        extra_seen: Arc<Notify>,
    },
    PrimaryFailsExtraStalls,
    PrimaryStallsExtraRedirect(&'static str),
    SlowPrimaryExtraStalls {
        primary_seen: Arc<Notify>,
        release_primary: Arc<Notify>,
        extra_seen: Arc<Notify>,
        frames: mpsc::UnboundedSender<GatewayFrame>,
    },
}

struct MockServer {
    address: SocketAddr,
    conns: Arc<AtomicUsize>,
    decides: Arc<AtomicUsize>,
    watches: Arc<AtomicUsize>,
    _serving: JoinSet<Result<(), tonic::transport::Error>>,
}

async fn start_stream_limited_server(
    max_streams: u32,
    welcome_controller_id: &'static str,
    max_decide_streams: u32,
    leader_for: fn(usize) -> LeaderInfo,
) -> MockServer {
    start_dial_server(
        max_streams,
        welcome_controller_id,
        max_decide_streams,
        leader_for,
        DialBehavior::Normal,
    )
    .await
}

async fn start_dial_server(
    max_streams: u32,
    welcome_controller_id: &'static str,
    max_decide_streams: u32,
    leader_for: fn(usize) -> LeaderInfo,
    behavior: DialBehavior,
) -> MockServer {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("bind listener");
    let address = listener.local_addr().expect("listener address");
    let conns = Arc::new(AtomicUsize::new(0));
    let decides = Arc::new(AtomicUsize::new(0));
    let watches = Arc::new(AtomicUsize::new(0));
    let leader_calls = Arc::new(AtomicUsize::new(0));
    let behavior = Arc::new(behavior);
    let (accepted, incoming) = mpsc::unbounded_channel();
    let mut serving = JoinSet::new();
    let conns_accept = Arc::clone(&conns);
    serving.spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let _ = stream.set_nodelay(true);
            conns_accept.fetch_add(1, Ordering::SeqCst);
            if accepted.send(Ok::<_, std::io::Error>(stream)).is_err() {
                break;
            }
        }
        Ok(())
    });

    let decides_route = Arc::clone(&decides);
    let watches_route = Arc::clone(&watches);
    let router = Router::new().fallback(move |request: HttpRequest| {
        let decides = Arc::clone(&decides_route);
        let watches = Arc::clone(&watches_route);
        let leader_calls = Arc::clone(&leader_calls);
        let behavior = Arc::clone(&behavior);
        async move {
            let path = request.uri().path();
            if path.ends_with("/Leader") {
                let turn = leader_calls.fetch_add(1, Ordering::SeqCst);
                let mut info = leader_for(turn);
                if turn > 0 {
                    match behavior.as_ref() {
                        DialBehavior::Barrier { extra_seen } => extra_seen.notify_one(),
                        DialBehavior::PrimaryFailsExtraStalls => std::future::pending::<()>().await,
                        DialBehavior::PrimaryStallsExtraRedirect(addr) => {
                            info = LeaderInfo {
                                controller_id: "ctrl-2".to_owned(),
                                is_leader: false,
                                address: (*addr).to_owned(),
                                term: WELCOME_TERM + 1,
                                protocol_max: 3,
                                ..LeaderInfo::default()
                            };
                        }
                        DialBehavior::SlowPrimaryExtraStalls { extra_seen, .. } => {
                            extra_seen.notify_one();
                            std::future::pending::<()>().await;
                        }
                        DialBehavior::Normal => {}
                    }
                }
                return Grpc::new(tonic_prost::ProstCodec::<LeaderInfo, LeaderRequest>::default())
                    .unary(FixedLeader(info), request)
                    .await
                    .map(Body::new);
            }
            if path.ends_with("/Session") {
                let mut told = welcome(16, GRACE);
                told.controller_id = welcome_controller_id.to_owned();
                told.max_decide_streams = max_decide_streams;
                let frame = ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(1),
                    frame: Some(controller_frame::Frame::Welcome(told)),
                    ..ControllerFrame::default()
                };
                if let DialBehavior::SlowPrimaryExtraStalls { frames, .. } = behavior.as_ref() {
                    return Grpc::new(
                        tonic_prost::ProstCodec::<ControllerFrame, GatewayFrame>::default(),
                    )
                    .streaming(
                        CaptureSession {
                            welcome: frame,
                            frames: frames.clone(),
                        },
                        request,
                    )
                    .await
                    .map(Body::new);
                }
                return grpc_open_stream(frame);
            }
            if path.ends_with("/Decide") {
                let principal = request
                    .headers()
                    .get(PRINCIPAL_ENTRY)
                    .and_then(|v| v.to_str().ok());
                assert_eq!(principal, Some(GATEWAY));
                let lane = u64::try_from(decides.fetch_add(1, Ordering::SeqCst) + 1)
                    .expect("lane fits u64");
                if lane == 1 {
                    match behavior.as_ref() {
                        DialBehavior::Barrier { extra_seen } => extra_seen.notified().await,
                        DialBehavior::PrimaryFailsExtraStalls => {
                            return Status::unavailable("primary down").into_http::<Body>();
                        }
                        DialBehavior::PrimaryStallsExtraRedirect(_) => {
                            std::future::pending::<()>().await;
                        }
                        DialBehavior::SlowPrimaryExtraStalls {
                            primary_seen,
                            release_primary,
                            ..
                        } => {
                            primary_seen.notify_one();
                            release_primary.notified().await;
                        }
                        DialBehavior::Normal => {}
                    }
                }
                return Grpc::new(
                    tonic_prost::ProstCodec::<DecideAnswer, DecideRequest>::default(),
                )
                .streaming(EchoDecide { lane }, request)
                .await
                .map(Body::new);
            }
            assert!(path.ends_with("/WatchWorkers"), "unexpected path {path}");
            watches.fetch_add(1, Ordering::SeqCst);
            let event = WorkerEvent {
                seq: 1,
                term: WELCOME_TERM,
                event: Some(worker_event::Event::Snapshot(WorkerSnapshot {
                    last: true,
                    ..WorkerSnapshot::default()
                })),
                ..WorkerEvent::default()
            };
            grpc_open_stream(event)
        }
    });
    serving.spawn(
        Server::builder()
            .max_concurrent_streams(max_streams)
            .add_routes(Routes::from(router))
            .serve_with_incoming(UnboundedReceiverStream::new(incoming)),
    );
    MockServer {
        address,
        conns,
        decides,
        watches,
        _serving: serving,
    }
}

#[tokio::test]
async fn five_stream_http2_limit_does_not_starve_watch_workers_or_readiness() {
    let server = start_stream_limited_server(5, "ctrl-1", 256, |_| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;

    let ready = Arc::new(Notify::new());
    let notify = Arc::clone(&ready);
    let settings = WorkerFollowerSettings::of(server.address.to_string(), None, GATEWAY.to_owned());
    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(Objects::<Members>::new(Arc::new(WorkerRegistry::new())));
    let keeper = LinkKeeper::start(settings, store, objects, move || notify.notify_one());

    within(ready.notified()).await;
    within(async {
        while !keeper.has_first_snapshot() {
            tokio::task::yield_now().await;
        }
    })
    .await;

    assert!(keeper.has_first_snapshot());
    assert!(keeper.link().stands());
    assert_eq!(
        keeper
            .link()
            .shared
            .state()
            .open
            .as_ref()
            .expect("open session")
            .lanes
            .len(),
        4
    );
    assert_eq!(server.conns.load(Ordering::SeqCst), 2);
    assert_eq!(server.decides.load(Ordering::SeqCst), 4);
    assert_eq!(server.watches.load(Ordering::SeqCst), 1);

    let mut answered_lanes = FxHashSet::default();
    for id in [1, 5, 2, 6, 3, 7, 4, 8u8] {
        let (dec, _) = within(keeper.link().ask(request(id), WAIT))
            .await
            .expect("ask answered");
        answered_lanes.insert(dec.leases[0].id);
    }
    assert_eq!(answered_lanes.len(), 4);

    keeper.stop().await;
}

#[tokio::test]
async fn extra_decide_connection_guards_single_lane_and_leader_mismatch() {
    let single = start_stream_limited_server(5, "ctrl-1", 1, |_| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", single.address)).expect("URI");
    let link = Link::connect(endpoint, GATEWAY)
        .await
        .expect("single-lane connect");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );
    assert_eq!(single.conns.load(Ordering::SeqCst), 1);
    assert_eq!(single.decides.load(Ordering::SeqCst), 1);

    let stepped_down = start_stream_limited_server(5, "ctrl-1", 256, |turn| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: turn == 0,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", stepped_down.address)).expect("URI");
    let link = Link::connect(endpoint, GATEWAY)
        .await
        .expect("fallback on standby");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );
    assert_eq!(stepped_down.decides.load(Ordering::SeqCst), 1);

    let split = start_stream_limited_server(5, "ctrl-1", 256, |turn| LeaderInfo {
        controller_id: if turn == 0 { "ctrl-1" } else { "ctrl-2" }.to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", split.address)).expect("URI");
    let link = Link::connect(endpoint, GATEWAY)
        .await
        .expect("fallback on different controller");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );
    assert_eq!(split.decides.load(Ordering::SeqCst), 1);

    let stale_extra = start_stream_limited_server(5, "ctrl-1", 256, |turn| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: if turn == 0 {
            LEADER_TERM
        } else {
            WELCOME_TERM - 1
        },
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", stale_extra.address)).expect("URI");
    let link = Link::connect(endpoint, GATEWAY)
        .await
        .expect("fallback on lower-term extra peer");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );
    assert_eq!(link.term_floor(), WELCOME_TERM);
    assert_eq!(stale_extra.decides.load(Ordering::SeqCst), 1);

    let anonymous = start_stream_limited_server(5, "", 256, |_| LeaderInfo {
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", anonymous.address)).expect("URI");
    let link = Link::connect(endpoint, GATEWAY)
        .await
        .expect("anonymous controller opens all lanes");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        4
    );
    assert_eq!(anonymous.conns.load(Ordering::SeqCst), 2);
    assert_eq!(anonymous.decides.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn extra_decide_higher_term_persists_floor_and_aborts_stale_dial() {
    let redirect = start_stream_limited_server(5, "ctrl-1", 256, |turn| {
        if turn == 0 {
            LeaderInfo {
                controller_id: "ctrl-1".to_owned(),
                is_leader: true,
                term: LEADER_TERM,
                protocol_max: 3,
                ..LeaderInfo::default()
            }
        } else {
            LeaderInfo {
                controller_id: "ctrl-2".to_owned(),
                is_leader: false,
                address: "127.0.0.1:9999".to_owned(),
                term: WELCOME_TERM + 1,
                protocol_max: 3,
                ..LeaderInfo::default()
            }
        }
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", redirect.address)).expect("URI");
    let link = Link::idle();
    let err = within(link.redial(endpoint, GATEWAY))
        .await
        .expect_err("term-5 redirect fails stale term-4 dial");
    assert!(
        matches!(err, Error::NotLeader(ref addr) if addr == "127.0.0.1:9999"),
        "{err:?}"
    );
    assert_eq!(link.term_floor(), WELCOME_TERM + 1);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());
    assert!(redirect.decides.load(Ordering::SeqCst) <= 1);

    let reelected = start_stream_limited_server(5, "ctrl-1", 256, |turn| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        address: "127.0.0.1:9998".to_owned(),
        term: if turn == 0 {
            LEADER_TERM
        } else {
            WELCOME_TERM + 1
        },
        protocol_max: 3,
        ..LeaderInfo::default()
    })
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", reelected.address)).expect("URI");
    let link = Link::idle();
    let err = within(link.redial(endpoint, GATEWAY))
        .await
        .expect_err("same-controller newer term fails stale dial");
    assert!(
        matches!(err, Error::NotLeader(ref addr) if addr == "127.0.0.1:9998"),
        "{err:?}"
    );
    assert_eq!(link.term_floor(), WELCOME_TERM + 1);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());
}

#[tokio::test]
async fn concurrent_primary_and_extra_decide_dial_opens_and_cancels_together() {
    let leader = |_: usize| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    };

    let barrier = start_dial_server(
        5,
        "ctrl-1",
        256,
        leader,
        DialBehavior::Barrier {
            extra_seen: Arc::new(Notify::new()),
        },
    )
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", barrier.address)).expect("URI");
    let link = Link::idle();
    within(link.redial(endpoint, GATEWAY))
        .await
        .expect("primary and extra open concurrently");
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        4
    );
    assert_eq!(barrier.conns.load(Ordering::SeqCst), 2);
    assert_eq!(barrier.decides.load(Ordering::SeqCst), 4);

    let primary_fail = start_dial_server(
        5,
        "ctrl-1",
        256,
        leader,
        DialBehavior::PrimaryFailsExtraStalls,
    )
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", primary_fail.address)).expect("URI");
    let link = Link::idle();
    let err = within(link.redial(endpoint, GATEWAY))
        .await
        .expect_err("primary failure cancels stalled extra");
    assert!(matches!(err, Error::Status(_)), "{err:?}");
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());

    let extra_redirect = start_dial_server(
        5,
        "ctrl-1",
        256,
        leader,
        DialBehavior::PrimaryStallsExtraRedirect("127.0.0.1:9997"),
    )
    .await;
    let endpoint =
        Endpoint::from_shared(format!("http://{}", extra_redirect.address)).expect("URI");
    let link = Link::idle();
    let err = within(link.redial(endpoint, GATEWAY))
        .await
        .expect_err("extra term-5 redirect cancels stalled primary");
    assert!(
        matches!(err, Error::NotLeader(ref addr) if addr == "127.0.0.1:9997"),
        "{err:?}"
    );
    assert_eq!(link.term_floor(), WELCOME_TERM + 1);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());
}

#[tokio::test(start_paused = true)]
async fn concurrent_primary_and_extra_decide_dial_keeps_completion_within_grace() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(completed(1));
    advance(Duration::from_secs(2)).await;
    tokio::time::resume();

    let primary_seen = Arc::new(Notify::new());
    let release_primary = Arc::new(Notify::new());
    let extra_seen = Arc::new(Notify::new());
    let (frames_tx, mut frames_rx) = mpsc::unbounded_channel();
    let server = start_dial_server(
        5,
        "ctrl-1",
        256,
        |_| LeaderInfo {
            controller_id: "ctrl-1".to_owned(),
            is_leader: true,
            term: WELCOME_TERM,
            protocol_max: 3,
            ..LeaderInfo::default()
        },
        DialBehavior::SlowPrimaryExtraStalls {
            primary_seen: Arc::clone(&primary_seen),
            release_primary: Arc::clone(&release_primary),
            extra_seen: Arc::clone(&extra_seen),
            frames: frames_tx,
        },
    )
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", server.address)).expect("URI");
    let dial_link = link.clone();
    let mut dial = JoinSet::new();
    dial.spawn(async move { dial_link.redial(endpoint, GATEWAY).await });

    within(primary_seen.notified()).await;
    within(extra_seen.notified()).await;

    tokio::time::pause();
    advance(Duration::from_secs(4)).await;
    tokio::time::resume();
    release_primary.notify_one();

    within(dial.join_next())
        .await
        .expect("dial task joined")
        .expect("dial task did not panic")
        .expect("redial degrades cleanly to one lane under one deadline");
    assert!(link.stands());
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );

    let first = within(frames_rx.recv()).await.expect("hello frame");
    assert!(matches!(first.frame, Some(gateway_frame::Frame::Hello(_))));
    let report = within(frames_rx.recv()).await.expect("completion frame");
    assert_eq!(report.frame, Some(completed(1)));
}

struct PanicWaker {
    msg: &'static str,
    ran: AtomicBool,
}

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        panic!("{}", self.msg);
    }
}

async fn assert_close_contains_waker_panics(
    fill_queue: bool,
    trigger: impl FnOnce(&Link, u64) + std::panic::UnwindSafe,
) {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;

    let ask_waker = Arc::new(PanicWaker {
        msg: "pending ask waker panic",
        ran: AtomicBool::new(false),
    });
    let waker1 = Waker::from(Arc::clone(&ask_waker));
    let mut cx1 = Context::from_waker(&waker1);
    let mut asked = pin!(link.ask(request(1), WAIT));
    assert!(asked.as_mut().poll(&mut cx1).is_pending());

    let closed_waker = Arc::new(PanicWaker {
        msg: "closed waker panic",
        ran: AtomicBool::new(false),
    });
    let waker2 = Waker::from(Arc::clone(&closed_waker));
    let mut cx2 = Context::from_waker(&waker2);
    let mut closed = pin!(link.closed());
    assert!(closed.as_mut().poll(&mut cx2).is_pending());

    if fill_queue {
        for _ in 0..FRAME_QUEUE {
            link.queue_frame(gone(7));
        }
    }

    let err = catch_unwind(AssertUnwindSafe(|| trigger(&link, session)))
        .expect_err("first waker panic resumes");
    assert_eq!(
        err.downcast_ref::<String>().map(String::as_str),
        Some("pending ask waker panic")
    );
    assert!(ask_waker.ran.load(Ordering::SeqCst));
    assert!(closed_waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());
    assert!(link.shared.state().seated.is_none());
    assert!(!link.shared.is_current_session(session + 1));

    peer.close_streams();
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn open_drop_contained_isolates_multiple_waker_panics_on_close() {
    assert_close_contains_waker_panics(false, |link, session| {
        link.shared
            .end(link.shared.state(), session, Error::LinkEnded);
    })
    .await;
    assert_close_contains_waker_panics(true, |link, _| {
        link.queue_frame(gone(8));
    })
    .await;
    assert_close_contains_waker_panics(true, |link, _| {
        link.spec_ack(7, Ok(()));
    })
    .await;
    assert_close_contains_waker_panics(true, |link, _| {
        let _ = link.veto(WorkerId(7), BREAKER, HALF_MINUTE);
    })
    .await;
    assert_close_contains_waker_panics(false, |link, _| {
        let _seat = seated(link);
    })
    .await;
}
