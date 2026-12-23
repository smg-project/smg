use std::{
    convert::Infallible,
    future::{ready, Ready},
    net::{Ipv4Addr, SocketAddr},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::atomic::AtomicUsize,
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
    let (decide, decisions) = mpsc::unbounded_channel();
    let readers = link
        .shared
        .start(
            seat.session(),
            welcome(1, GRACE),
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(decisions),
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
    Shared::end(shared.state(), first, Error::LinkEnded);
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
fn is_current_session_tracks_seat_start_unseat_and_close() {
    channel_sends::block_in_thread("decide_requests during close", || async {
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

        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let session = peer.link.shared.state().session;
        for _ in 0..FRAME_QUEUE {
            peer.link.queue_frame(gone(7));
        }
        closes(&peer.link, || {
            let _ = peer.link.veto(
                WorkerId(7),
                gateway_veto::Kind::Breaker,
                Duration::from_secs(30),
            );
        })
        .await;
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
        assert!(!peer.link.shared.is_current_session(old_session + 1));

        let mut peer = Peer::new(1);
        drop(
            peer.link
                .shared
                .begin(request(9), None, 0)
                .expect("queued request"),
        );
        let mut requests = peer.requests;
        let controller = peer.controller.take();
        let decide = peer.decide.take();
        let readers = peer.readers;
        let weak = Arc::downgrade(&peer.link.shared);
        drop(peer.link);
        assert!(weak.upgrade().is_none());
        assert!(matches!(poll(pin!(requests.next())), Poll::Ready(None)));
        drop(controller);
        drop(decide);
        Peer::readers_end(readers).await;
    });
}

async fn assert_close_contains_waker_panics(
    fill_queue: bool,
    trigger: impl FnOnce(&Link, u64) + std::panic::UnwindSafe,
) {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;

    let (ask_waker, waker1) = panic_waker("pending ask waker panic");
    let mut cx1 = Context::from_waker(&waker1);
    let mut asked = pin!(link.ask(request(1), WAIT));
    assert!(asked.as_mut().poll(&mut cx1).is_pending());

    let (closed_waker, waker2) = panic_waker("closed waker panic");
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
    assert_eq!(panic_str(err.as_ref()), Some("pending ask waker panic"));
    assert!(ask_waker.ran.load(Ordering::SeqCst));
    assert!(closed_waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());
    assert!(link.shared.state().seated.is_none());
    assert!(!link.shared.is_current_session(session));
    assert!(!link.shared.is_current_session(session + 1));

    peer.close_streams();
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn open_drop_contained_isolates_multiple_waker_panics_on_close() {
    assert_close_contains_waker_panics(false, |link, session| {
        Shared::end(link.shared.state(), session, Error::LinkEnded);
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
        let _ = link.veto(
            WorkerId(7),
            gateway_veto::Kind::Breaker,
            Duration::from_secs(30),
        );
    })
    .await;
    assert_close_contains_waker_panics(false, |link, _| {
        let _seat = seated(link);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn early_turns_deduplicate_prune_and_refresh_gone() {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;
    let send_turns = |tickets: Vec<u64>| {
        link.shared.read_session(
            session,
            ControllerFrame {
                term: WELCOME_TERM,
                frame: Some(controller_frame::Frame::Turns(Turns { tickets })),
                ..ControllerFrame::default()
            },
        );
    };

    let bound = u64::try_from(TURNS).expect("TURNS fits in u64");
    send_turns((1..=bound / 2).collect());
    advance(DISPATCH_TTL - Duration::from_secs(1)).await;
    let second_wave = Instant::now();
    send_turns((bound / 2 + 1..=bound).collect());
    assert!(link.stands());
    assert_eq!(link.shared.state().turned.len(), TURNS);

    advance(Duration::from_millis(100)).await;
    let replayed_at = Instant::now();
    send_turns(vec![1, bound / 2, bound / 2, bound]);
    assert!(link.stands());
    assert_eq!(link.shared.state().turned.len(), TURNS);
    assert_eq!(link.shared.state().turned.get(&1), Some(&replayed_at));
    assert_eq!(
        link.shared.state().turned.get(&(bound / 2)),
        Some(&replayed_at)
    );
    assert_eq!(
        link.shared.state().turned.get(&(bound / 2 + 1)),
        Some(&second_wave)
    );

    advance(Duration::from_millis(900)).await;
    send_turns((bound + 1..=bound + bound / 2 - 2).collect());
    assert!(link.stands());
    assert_eq!(link.shared.state().turned.len(), TURNS);
    assert!(!link.shared.state().turned.contains_key(&2));
    assert!(link.shared.state().turned.contains_key(&1));
    assert!(link.shared.state().turned.contains_key(&(bound / 2 + 1)));
    assert!(link.shared.state().turned.contains_key(&(bound + 1)));

    for id in 10_000..10_000 + bound {
        link.lets_go(id);
    }
    link.lets_go(10_000);
    link.lets_go(10_000 + bound);
    {
        let state = link.shared.state();
        assert_eq!(state.gone_ids.len(), TURNS);
        assert!(state.gone_ids.contains_key(&10_000));
        assert!(!state.gone_ids.contains_key(&10_001));
        assert!(state.gone_ids.contains_key(&(10_000 + bound)));
    }
    send_turns(vec![10_000, 10_000 + bound - 1]);
    assert!(link.stands());
    assert!(!link.shared.state().turned.contains_key(&10_000));

    let need = 2 * TURNS - link.shared.state().gone.len();
    for _ in 0..need {
        link.lets_go(10_000);
    }
    assert_eq!(link.shared.state().gone.len(), 2 * TURNS);
    link.lets_go(10_000);
    {
        let state = link.shared.state();
        assert_eq!(state.gone_ids.len(), TURNS);
        assert_eq!(state.gone.len(), TURNS);
        assert!(state.gone.capacity() <= 2 * TURNS);
    }

    send_turns(vec![10_001]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(link.shared.state().turned.is_empty());
    assert!(!link.shared.is_current_session(session));
    peer.close_streams();
    Peer::readers_end(peer.readers).await;
}

#[tokio::test(start_paused = true)]
async fn early_turn_survives_redial_for_unfiled_queued_ticket() {
    let mut peer = Peer::patient(8);
    peer.read_hello().await;
    let link = peer.link.clone();
    let session = link.shared.state().session;

    let mut asked = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    let queued = decide_answer::Answer::Decision(Decision {
        outcome: Some(decision::Outcome::Queue(Queue {
            ticket: 77,
            max_wait_micros: 30_000_000,
        })),
        ..Decision::default()
    });
    peer.answer(1, WELCOME_TERM, queued);
    within(asked).await.expect("queued answer");

    link.shared.read_session(
        session,
        ControllerFrame {
            term: WELCOME_TERM,
            frame: Some(controller_frame::Frame::Turns(Turns { tickets: vec![77] })),
            ..ControllerFrame::default()
        },
    );
    assert!(link.shared.state().turned.contains_key(&77));

    let mut old = peer.redial(8);
    old.close_streams();
    Peer::readers_end(old.readers).await;
    peer.read_hello().await;
    assert!(link.stands());
    assert!(link.shared.state().turned.contains_key(&77));

    let waiter = Waiter::for_test((Instant::now() + WAIT).into_std());
    link.file_waiter(77, &waiter);
    assert!(!link.shared.state().turned.contains_key(&77));
    assert!(!waiter.mark_turned());

    let next_session = link.shared.state().session;
    link.shared.read_session(
        next_session,
        ControllerFrame {
            term: WELCOME_TERM,
            frame: Some(controller_frame::Frame::Turns(Turns { tickets: vec![78] })),
            ..ControllerFrame::default()
        },
    );
    peer.end_session().await;
    assert!(link.shared.state().turned.contains_key(&78));
}

#[tokio::test(start_paused = true)]
async fn filed_and_gone_turns_skip_early_turn_pruning() {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;
    let send_turns = |tickets: Vec<u64>| {
        link.shared.read_session(
            session,
            ControllerFrame {
                term: WELCOME_TERM,
                frame: Some(controller_frame::Frame::Turns(Turns { tickets })),
                ..ControllerFrame::default()
            },
        );
    };

    send_turns(vec![81]);
    let waiter = Waiter::for_test((Instant::now() + WAIT).into_std());
    link.file_waiter(82, &waiter);
    link.lets_go(83);

    advance(DISPATCH_TTL).await;
    send_turns(vec![82, 83]);
    assert!(!waiter.mark_turned());
    assert!(link.shared.state().turned.contains_key(&81));

    send_turns(vec![84]);
    assert!(!link.shared.state().turned.contains_key(&81));
    assert!(link.shared.state().turned.contains_key(&84));

    peer.end_session().await;
}

#[tokio::test(start_paused = true)]
async fn files_consumes_early_turn_and_leaves_unturned_waiter_unmarked() {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let session = link.shared.state().session;
    let deadline = (Instant::now() + WAIT).into_std();
    let send_turns = |tickets: Vec<u64>| {
        link.shared.read_session(
            session,
            ControllerFrame {
                term: WELCOME_TERM,
                frame: Some(controller_frame::Frame::Turns(Turns { tickets })),
                ..ControllerFrame::default()
            },
        );
    };

    send_turns(vec![41, 42]);
    assert!(link.shared.state().turned.contains_key(&41));
    assert!(link.shared.state().turned.contains_key(&42));

    let early_waiter = Waiter::for_test(deadline);
    let plain_waiter = Waiter::for_test(deadline);
    {
        let mut state = link.shared.state();
        assert!(state.files(41, &early_waiter));
        assert!(!state.turned.contains_key(&41));
        assert!(state.tickets.contains_key(&41));
        assert!(!early_waiter.mark_turned());

        assert!(!state.files(43, &plain_waiter));
        assert!(state.tickets.contains_key(&43));
        assert!(state.turned.contains_key(&42));
    }
    assert!(plain_waiter.mark_turned());

    let filed_early = Waiter::for_test(deadline);
    let filed_plain = Waiter::for_test(deadline);
    link.file_waiter(42, &filed_early);
    assert!(!link.shared.state().turned.contains_key(&42));
    assert!(!filed_early.mark_turned());

    link.file_waiter(44, &filed_plain);
    assert!(link.shared.state().tickets.contains_key(&44));
    send_turns(vec![44]);
    assert!(!link.shared.state().turned.contains_key(&44));
    assert!(!filed_plain.mark_turned());

    send_turns(vec![44]);
    let replacement = Waiter::for_test(deadline);
    assert!(link.shared.state().files(44, &replacement));
    assert!(!replacement.mark_turned());

    send_turns(vec![45]);
    assert!(link.shared.state().turned.contains_key(&45));
    link.lets_go(45);
    assert!(!link.shared.state().turned.contains_key(&45));
    assert!(link.shared.state().gone_ids.contains_key(&45));

    peer.end_session().await;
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

struct LaneSession {
    number: u64,
    reports: Pin<Box<dyn Stream<Item = GatewayFrame>>>,
    controller: mpsc::UnboundedSender<Result<ControllerFrame, Status>>,
    answer_txs: Vec<mpsc::UnboundedSender<Result<DecideAnswer, Status>>>,
    req_streams: Vec<Pin<Box<dyn Stream<Item = DecideRequest>>>>,
    readers: Vec<JoinHandle<()>>,
}

impl LaneSession {
    async fn end(self) {
        drop((self.controller, self.answer_txs));
        Peer::readers_end(self.readers).await;
        drop(self.req_streams);
    }
}

fn start_lanes(shared: &Arc<Shared>, lanes: usize, window: u32, base_term: u64) -> LaneSession {
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (controller, session) = mpsc::unbounded_channel();
    let (req0_tx, req0_rx) = mpsc::unbounded_channel();
    let (ans0_tx, ans0_rx) = mpsc::unbounded_channel();
    let (seat, floor) = shared.seat(
        stub(Endpoint::from_static(NOWHERE)),
        LEADER_TERM,
        report,
        req0_tx,
    );
    let number = seat.session();
    let first = shared.hello(GATEWAY, floor, 3);
    let reports = Box::pin(shared.session_frames(number, first, reports));
    let mut told = welcome(window, Duration::ZERO);
    told.protocol = 3;
    told.max_decide_streams = if lanes > 1 { 256 } else { 1 };
    shared.welcomed(number, base_term, Some(0), &[]);
    let mut req_streams: Vec<Pin<Box<dyn Stream<Item = DecideRequest>>>> =
        vec![Box::pin(shared.decide_requests(number, req0_rx))];
    let mut answer_txs = vec![ans0_tx];
    let mut readers = shared
        .start(
            number,
            told,
            base_term,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(ans0_rx),
        )
        .expect("session starts")
        .into_iter()
        .collect::<Vec<_>>();
    drop(seat);
    let mut extra = Vec::new();
    for _ in 1..lanes {
        let (req_tx, req_rx) = mpsc::unbounded_channel();
        let (ans_tx, ans_rx) = mpsc::unbounded_channel();
        req_streams.push(Box::pin(shared.decide_requests(number, req_rx)));
        answer_txs.push(ans_tx);
        extra.push((req_tx, UnboundedReceiverStream::new(ans_rx)));
    }
    if !extra.is_empty() {
        readers.extend(shared.attach_lanes(number, None, extra));
    }
    LaneSession {
        number,
        reports,
        controller,
        answer_txs,
        req_streams,
        readers,
    }
}

fn read_turns(shared: &Arc<Shared>, session: u64, term: u64, tickets: Vec<u64>) {
    shared.read_session(
        session,
        ControllerFrame {
            term,
            frame: Some(controller_frame::Frame::Turns(Turns { tickets })),
            ..ControllerFrame::default()
        },
    );
}

#[tokio::test]
async fn striped_decide_streams_distribute_spill_credit_and_end_together() {
    let link = Link::idle();
    let mut s = start_lanes(&link.shared, 4, 16, WELCOME_TERM);
    assert_eq!(s.readers.len(), 5);

    let mut asks = Vec::new();
    for id in [1, 5, 2, 6, 3, 7, 4, 8u8] {
        let mut fut = Box::pin(link.ask(request(id), WAIT));
        assert!(poll(fut.as_mut()).is_pending(), "ask {id} queued");
        asks.push(fut);
    }

    let mut seen_per_lane = [0usize; 4];
    let mut lane_of_id = FxHashMap::default();
    for (lane, stream) in s.req_streams.iter_mut().enumerate() {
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

    for (lane, stream) in s.req_streams.iter_mut().enumerate() {
        while let Poll::Ready(Some(req)) = poll(pin!(stream.next())) {
            seen_per_lane[lane] += 1;
            lane_of_id.insert(req.request_id[0], lane);
        }
    }
    assert_eq!(seen_per_lane, [16, 16, 16, 16]);
    assert_eq!(lane_of_id.len(), 64);

    s.answer_txs[2]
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
    let routed = within(s.req_streams[2].next())
        .await
        .expect("spilled onto lane 2");
    assert_eq!(routed.request_id, [spill_id]);
    s.answer_txs[2]
        .send(Ok(DecideAnswer {
            request_id: vec![spill_id],
            term: WELCOME_TERM + 1,
            answer: Some(decision(99, &[Side::Single])),
            encode: None,
        }))
        .expect("answer on lane 2");
    let (dec, _) = within(spilled).await.expect("spilled ask answered");
    assert_eq!(dec.leases[0].id, 99);

    let last = s.answer_txs.pop().expect("lane 3 sender");
    closes(&link, || drop(last)).await;
    for fut in asks {
        assert!(matches!(within(fut).await, Err(DecisionUnavailable::Ended)));
    }
    s.end().await;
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
    let s = start_lanes(shared, 4, 0, WELCOME_TERM);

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
        s.answer_txs[lane]
            .send(Ok(DecideAnswer {
                request_id: Vec::new(),
                term,
                answer: Some(decide_answer::Answer::Credit(Credit { window })),
                encode: None,
            }))
            .expect("credit grant sent");
    };
    grant(1, WELCOME_TERM + 1, 1);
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
    assert_eq!(
        shared.state().open.as_ref().expect("open").lanes[0].credit,
        0
    );
    assert_eq!(poll(turn2.as_mut()), Poll::Ready(Turn::Now));
    assert_eq!(poll(turn3.as_mut()), Poll::Ready(Turn::Now));
    assert!(shared.state().roomless.is_empty());

    let t4 = held_ticket(raced_ask.place(&raced_req));
    assert_eq!(poll(pin!(engine.turn(t4))), Poll::Ready(Turn::Now));
    assert!(shared.state().roomless.is_empty());

    s.end().await;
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
    let mut s = start_lanes(shared, 4, 1_024, WELCOME_TERM);

    {
        let mut state = shared.state();
        let now = Instant::now();
        assert_eq!(state.turn_limit(now), 4 * TURNS);
        let saved = Arc::clone(&state.welcome);
        state.welcome = Arc::new(Welcome {
            decide_window: 2_048,
            ..(*saved).clone()
        });
        assert_eq!(state.turn_limit(now), 8_192);
        state.welcome = Arc::new(Welcome {
            decide_window: u32::MAX,
            ..(*saved).clone()
        });
        assert_eq!(state.turn_limit(now), UNANSWERED);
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
        let sent = within(s.req_streams[*lane].next())
            .await
            .expect("extra lane received request");
        assert_eq!(sent.request_id, req.request_id.expect("id").as_bytes());
        pending_asks.push((*lane, sent.request_id, fut));
    }

    let send_turns = |term: u64, tickets: Vec<u64>| {
        s.controller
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
        s.answer_txs[*lane]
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
    assert!(!shared.is_current_session(s.number));

    s.end().await;
}

#[tokio::test(start_paused = true)]
async fn four_to_one_lane_reconnect_retires_obsolete_dedupes_replays_and_keeps_standing_turns() {
    let link = Link::idle();
    let shared = &link.shared;

    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    for (i, chunk) in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s0.number,
            WELCOME_TERM + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert_eq!(shared.state().turned.len(), 2_048);

    advance(Duration::from_secs(1)).await;
    let s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 5);
    s0.end().await;
    assert!(shared.state().turned.is_empty());
    read_turns(shared, s1.number, WELCOME_TERM + 5, vec![4_000]);
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 1);

    let mut s2 = start_lanes(shared, 4, 1_024, WELCOME_TERM + 10);
    s1.end().await;

    let engine = holding_engine();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let list = PublishedList::new(Arc::from([]));
    let standing_req = PlaceRequest {
        request_id: Some("standing-1"),
        ..PlaceRequest::of("m", WorkerLists::Single(list.lent()))
    };
    let lane_1 = lane_of(fingerprint(b"standing-1"), 4);
    let mut standing_ask = Box::pin(engine.place_asked(&link, &objects, &standing_req, WAIT));
    assert!(poll(standing_ask.as_mut()).is_pending());
    let sent_1 = within(s2.req_streams[lane_1].next())
        .await
        .expect("standing-1 sent on home lane");
    s2.answer_txs[lane_1]
        .send(Ok(DecideAnswer {
            request_id: sent_1.request_id,
            term: WELCOME_TERM + 10,
            answer: Some(decide_answer::Answer::Decision(Decision {
                outcome: Some(decision::Outcome::Queue(Queue {
                    ticket: 1,
                    max_wait_micros: 30_000_000,
                })),
                ..Decision::default()
            })),
            encode: None,
        }))
        .expect("standing-1 queue answer sent");
    let standing_asked = within(standing_ask).await;
    assert!(standing_asked.unavailable().is_none());

    let now = Instant::now();
    {
        let mut state = shared.state();
        for id in 2..=2_048u64 {
            state.answered(id, now + Duration::from_secs(30), now);
        }
    }
    for (i, chunk) in (1..=2_560u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s2.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert_eq!(shared.state().turned.len(), 2_560);

    advance(Duration::from_secs(1)).await;
    let s3 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 20);
    s2.end().await;

    assert_eq!(shared.state().turned.len(), 2_048);
    assert!(!shared.state().turned.contains_key(&2_049));

    for chunk in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS) {
        read_turns(shared, s3.number, WELCOME_TERM + 20, chunk.to_vec());
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2_048);

    read_turns(
        shared,
        s3.number,
        WELCOME_TERM + 21,
        (5_001..=6_024).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 3_072);

    let Err(Unplaced::Held(t1)) = standing_asked.place(&standing_req) else {
        panic!("expected held standing ticket 1");
    };
    assert_eq!(t1.id, 1);
    assert_eq!(poll(pin!(engine.turn(t1))), Poll::Ready(Turn::Now));
    for id in 2..=2_048u64 {
        shared.lets_go(id);
    }
    assert!(shared.state().unfiled.is_empty());
    assert!(shared.state().unfiled_ids.is_empty());
    assert_eq!(shared.state().turned.len(), 1_024);

    advance(DISPATCH_TTL).await;
    read_turns(
        shared,
        s3.number,
        WELCOME_TERM + 22,
        (7_001..=8_024).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), TURNS);

    read_turns(shared, s3.number, WELCOME_TERM + 23, vec![9_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));

    s3.end().await;
}

#[tokio::test(start_paused = true)]
async fn prev_window_drains_turns_accepted_or_refreshed_before_accept_until() {
    let link = Link::idle();
    let shared = &link.shared;
    let s2 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    {
        let mut state = shared.state();
        for id in 1..=2_048u64 {
            state.answered(id, now + Duration::from_secs(30), now);
        }
    }
    for (i, chunk) in (1..=2_560u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s2.number,
            WELCOME_TERM + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert_eq!(shared.state().turned.len(), 2_560);

    advance(Duration::from_secs(1)).await;
    let s3 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s2.end().await;
    assert_eq!(shared.state().turned.len(), 2_048);

    advance(Duration::from_millis(50)).await;
    for chunk in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS) {
        read_turns(shared, s3.number, WELCOME_TERM + 10, chunk.to_vec());
    }
    read_turns(
        shared,
        s3.number,
        WELCOME_TERM + 11,
        (5_001..=6_024).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 3_072);

    for id in 1..=2_048u64 {
        shared.lets_go(id);
    }
    assert!(shared.state().unfiled.is_empty());
    assert!(shared.state().unfiled_ids.is_empty());
    assert_eq!(shared.state().turned.len(), TURNS);

    advance(DISPATCH_TTL - Duration::from_millis(50)).await;
    read_turns(
        shared,
        s3.number,
        WELCOME_TERM + 12,
        (7_001..=8_024).collect(),
    );
    assert!(link.stands());
    assert!(link.ended().is_none());
    assert_eq!(shared.state().turned.len(), 2 * TURNS);

    advance(Duration::from_millis(50)).await;
    read_turns(shared, s3.number, WELCOME_TERM + 13, vec![9_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s3.end().await;

    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    {
        let mut state = shared.state();
        for id in 1..=2_048u64 {
            state.answered(id, now + Duration::from_secs(2), now);
        }
    }
    for (i, chunk) in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s0.number,
            WELCOME_TERM + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    advance(Duration::from_secs(1)).await;
    let s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    assert_eq!(shared.state().turned.len(), 2_048);

    advance(Duration::from_millis(50)).await;
    for chunk in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS) {
        read_turns(shared, s1.number, WELCOME_TERM + 10, chunk.to_vec());
    }
    advance(DISPATCH_TTL - Duration::from_millis(50)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 11, vec![9_001]);
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2_049);

    advance(Duration::from_millis(50)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 12, vec![9_002]);
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2);
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    s1.end().await;

    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    advance(Duration::from_secs(1)).await;
    let s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    advance(Duration::from_millis(50)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 10, vec![1]);
    advance(DISPATCH_TTL - Duration::from_millis(50)).await;
    // Turn arriving at/after accept_until does not push drain_until further out.
    read_turns(shared, s1.number, WELCOME_TERM + 11, vec![2]);
    advance(Duration::from_millis(50)).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    s1.end().await;

    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    advance(Duration::from_secs(1)).await;
    let s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    advance(DISPATCH_TTL - Duration::from_millis(1)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 10, (1..=1_024).collect());
    advance(Duration::from_millis(1)).await;
    read_turns(
        shared,
        s1.number,
        WELCOME_TERM + 11,
        (2_001..=3_024).collect(),
    );
    assert!(link.stands());
    advance(DISPATCH_TTL).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    s1.end().await;
}

async fn send_queue_reply(
    link: &Link,
    req_stream: &mut Pin<Box<dyn Stream<Item = DecideRequest>>>,
    ans_tx: &mpsc::UnboundedSender<Result<DecideAnswer, Status>>,
    req_id: u8,
    term: u64,
    ticket: u64,
) {
    let pending = link
        .shared
        .begin(request(req_id), None, 0)
        .expect("ask queued");
    let sent = within(req_stream.next()).await.expect("ask sent");
    ans_tx
        .send(Ok(DecideAnswer {
            request_id: sent.request_id,
            term,
            answer: Some(decide_answer::Answer::Decision(Decision {
                outcome: Some(decision::Outcome::Queue(Queue {
                    ticket,
                    max_wait_micros: 30_000_000,
                })),
                ..Decision::default()
            })),
            encode: None,
        }))
        .expect("queue reply sent");
    assert!(matches!(
        within(pending.wait()).await,
        Ok(Answer::Decision(_, _))
    ));
}

#[tokio::test(start_paused = true)]
async fn turn_limit_stays_monotonic_on_unfiled_overflow_and_post_prev_window_queue_reply() {
    let link = Link::idle();
    let shared = &link.shared;
    let mut s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    let expiry = now + TICKET_KEPT + Duration::from_secs(30);
    {
        let mut state = shared.state();
        for id in 1..=u64::try_from(4 * TURNS).expect("window fits u64") {
            state.answered(id, expiry, now);
        }
    }
    assert_eq!(shared.state().unfiled_ids.len(), 4 * TURNS);
    assert!(shared.state().unfiled_until.is_none());

    let lane = lane_of(fingerprint(&[1]), 4);
    send_queue_reply(
        &link,
        &mut s0.req_streams[lane],
        &s0.answer_txs[lane],
        1,
        WELCOME_TERM,
        4_097,
    )
    .await;
    assert_eq!(shared.state().unfiled_ids.len(), 4 * TURNS);
    assert!(shared.state().unfiled_until.is_some());

    advance(Duration::from_secs(1)).await;
    let mut s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    advance(DISPATCH_TTL).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    assert_eq!(shared.state().turn_limit(Instant::now()), 5 * TURNS + 1);

    send_queue_reply(
        &link,
        &mut s1.req_streams[0],
        &s1.answer_txs[0],
        2,
        WELCOME_TERM + 10,
        4_098,
    )
    .await;
    assert_eq!(shared.state().unfiled_ids.len(), TURNS);
    assert_eq!(shared.state().turn_limit(Instant::now()), 5 * TURNS + 2);

    for (i, chunk) in (1..=u64::try_from(5 * TURNS + 2).expect("cap fits u64"))
        .collect::<Vec<_>>()
        .chunks(TURNS)
        .enumerate()
    {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 5 * TURNS + 2);

    read_turns(shared, s1.number, WELCOME_TERM + 20, vec![99_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s1.end().await;

    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let t0 = Instant::now();
    let standing_expiry = t0 + TICKET_KEPT + Duration::from_secs(30);
    {
        let mut state = shared.state();
        for id in 1..=2_500u64 {
            state.answered(id, standing_expiry, t0);
        }
    }
    assert_eq!(shared.state().unfiled_ids.len(), 2_500);
    assert!(shared.state().unfiled_until.is_none());

    advance(Duration::from_secs(1)).await;
    let mut s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    advance(DISPATCH_TTL).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS + 2_500);

    for (i, chunk) in (1..=2_500u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2_500);

    send_queue_reply(
        &link,
        &mut s1.req_streams[0],
        &s1.answer_txs[0],
        3,
        WELCOME_TERM + 15,
        9_001,
    )
    .await;
    assert_eq!(shared.state().unfiled_ids.len(), TURNS);
    assert!(shared.state().unfiled_until.is_some());
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS + 2_501);

    read_turns(
        shared,
        s1.number,
        WELCOME_TERM + 16,
        (10_001..=11_024).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2_500 + TURNS);

    send_queue_reply(
        &link,
        &mut s1.req_streams[0],
        &s1.answer_txs[0],
        4,
        WELCOME_TERM + 17,
        9_002,
    )
    .await;
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS + 2_502);

    advance(standing_expiry.saturating_duration_since(Instant::now())).await;
    {
        let mut state = shared.state();
        let now = Instant::now();
        state.prune_turned(now);
        assert!(state.unfiled_until.is_none());
        assert_eq!(state.unfiled_ids.len(), 2);
        assert_eq!(state.turn_limit(now), TURNS + 2);
    }
    advance(Duration::from_secs(10)).await;
    {
        let mut state = shared.state();
        let now = Instant::now();
        state.prune_turned(now);
        assert!(state.unfiled_ids.is_empty());
        assert!(state.unfiled.is_empty());
        assert_eq!(state.turn_limit(now), TURNS);
    }
    s1.end().await;
}

#[tokio::test(start_paused = true)]
async fn striped_released_ticket_history_covers_aggregate_window_of_cancellations() {
    let link = Link::idle();
    let shared = &link.shared;
    let s = start_lanes(shared, 4, 1_024, WELCOME_TERM);

    for ticket in 1..=3_072u64 {
        shared.lets_go(ticket);
    }

    for (i, chunk) in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s.number,
            WELCOME_TERM + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert!(shared.state().turned.is_empty());

    for (i, chunk) in (10_001..=14_096u64)
        .collect::<Vec<_>>()
        .chunks(TURNS)
        .enumerate()
    {
        read_turns(
            shared,
            s.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 4 * TURNS);

    read_turns(shared, s.number, WELCOME_TERM + 20, vec![20_000]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));

    s.end().await;
}

#[tokio::test(start_paused = true)]
async fn unchanged_four_lane_reconnect_reserves_bounded_replay_capacity_for_lost_queue_replies() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let waiter = Waiter::for_test((Instant::now() + WAIT).into_std());
    shared.file_waiter(999_001, &waiter);

    let mut s1 = start_lanes(shared, 4, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    let hello = within(s1.reports.next()).await.expect("hello sent");
    let Some(gateway_frame::Frame::Hello(body)) = hello.frame else {
        panic!("expected Hello frame, got {hello:?}");
    };
    assert!(!body.resume, "filed ticket keeps Hello.resume false");
    assert!(shared.state().unfiled_ids.is_empty());

    for (i, chunk) in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert_eq!(shared.state().turned.len(), 2_048);

    for (i, chunk) in (10_001..=12_049u64)
        .collect::<Vec<_>>()
        .chunks(TURNS)
        .enumerate()
    {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 20 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 4_097);

    // Bounded at open_window + prev_limit (8_192).
    for (i, chunk) in (20_001..=24_095u64)
        .collect::<Vec<_>>()
        .chunks(TURNS)
        .enumerate()
    {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 30 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 8 * TURNS);

    read_turns(shared, s1.number, WELCOME_TERM + 40, vec![99_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s1.end().await;
}

#[tokio::test(start_paused = true)]
async fn four_to_one_fallback_after_five_second_optional_dial_timeout_preserves_prev_window() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);

    // Seat closes the 4-lane session before Welcome + slow dial elapse > 5s.
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (controller, session) = mpsc::unbounded_channel();
    let (req_tx, req_rx) = mpsc::unbounded_channel();
    let (seat, floor) = shared.seat(
        stub(Endpoint::from_static(NOWHERE)),
        LEADER_TERM,
        report,
        req_tx,
    );
    let number = seat.session();
    let first = shared.hello(GATEWAY, floor, 3);
    let _reports = Box::pin(shared.session_frames(number, first, reports));
    s0.end().await;

    advance(ANSWER_WAIT + Duration::from_secs(1)).await;

    let mut told = welcome(1_024, Duration::ZERO);
    told.protocol = 3;
    told.max_decide_streams = 1;
    shared.welcomed(number, WELCOME_TERM + 10, Some(0), &[]);
    let (ans_tx, ans_rx) = mpsc::unbounded_channel();
    let _req_stream = Box::pin(shared.decide_requests(number, req_rx));
    let readers = shared
        .start(
            number,
            told,
            WELCOME_TERM + 10,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(ans_rx),
        )
        .expect("1-lane fallback starts");
    drop(seat);

    for (i, chunk) in (1..=2_048u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 2_048);

    read_turns(
        shared,
        number,
        WELCOME_TERM + 20,
        (10_001..=11_024).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 3_072);

    advance(DISPATCH_TTL).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS);

    drop((controller, ans_tx));
    Peer::readers_end(readers).await;
}

#[tokio::test(start_paused = true)]
async fn partial_replay_keeps_allowance_until_carry_over_turns_expire() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;

    advance(Duration::from_millis(4_900)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 10, (1..=1_023).collect());
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 1_023);

    advance(Duration::from_millis(200)).await;
    read_turns(shared, s1.number, WELCOME_TERM + 11, vec![2_001, 2_002]);
    assert!(link.stands());
    assert!(link.ended().is_none());
    assert_eq!(shared.state().turned.len(), 1_025);

    advance(Duration::from_millis(4_800)).await;
    assert_eq!(shared.state().window_limit(Instant::now()), TURNS);
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS);

    read_turns(
        shared,
        s1.number,
        WELCOME_TERM + 12,
        (3_001..=4_022).collect(),
    );
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), TURNS);

    read_turns(shared, s1.number, WELCOME_TERM + 13, vec![9_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s1.end().await;
}

#[tokio::test(start_paused = true)]
async fn unfiled_removes_in_o1_skips_tombstones_and_compacts_bounded() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    let expiry = now + Duration::from_secs(30);
    let cap = u64::try_from(4 * TURNS).expect("window fits u64");
    {
        let mut state = shared.state();
        for id in 1..=cap {
            state.answered(id, expiry, now);
        }
        assert_eq!(state.unfiled_ids.len(), 4 * TURNS);
        // Updating an existing unfiled id does not spuriously trip unfiled_until.
        state.answered(cap, expiry, now);
        assert_eq!(state.unfiled_ids.len(), 4 * TURNS);
        assert!(state.unfiled_until.is_none());
    }

    // Keep id 1 at the front so 4,095 tombstones sit behind it until compaction runs.
    for id in 2..=cap {
        shared.lets_go(id);
    }
    assert_eq!(shared.state().unfiled_ids.len(), 1);
    {
        let mut state = shared.state();
        state.answered(9_001, expiry, now);
        assert_eq!(state.unfiled_ids.len(), 2);
        assert_eq!(state.unfiled.len(), 2);
    }
    shared.lets_go(1);
    let waiter = Waiter::for_test((Instant::now() + WAIT).into_std());
    shared.file_waiter(9_001, &waiter);
    assert!(shared.state().unfiled_ids.is_empty());
    assert!(shared.state().unfiled.is_empty());
    s0.end().await;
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
    PrimaryFailsExtraStalls,
    SlowExtra {
        extra_seen: Arc<Notify>,
        release_extra: Arc<Notify>,
        frames: mpsc::UnboundedSender<GatewayFrame>,
    },
    LimitedPermits {
        cap: usize,
        before_primary_reserved: Arc<AtomicUsize>,
    },
}

struct MockServer {
    address: SocketAddr,
    conns: Arc<AtomicUsize>,
    leader_calls: Arc<AtomicUsize>,
    decides: Arc<AtomicUsize>,
    watches: Arc<AtomicUsize>,
    _serving: JoinSet<Result<(), tonic::transport::Error>>,
}

async fn wait_lanes(link: &Link, target: usize) {
    within(async {
        while link
            .shared
            .state()
            .open
            .as_ref()
            .is_some_and(|open| open.lanes.len() < target)
        {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

async fn wait_count(counter: &AtomicUsize, target: usize) {
    within(async {
        while counter.load(Ordering::SeqCst) < target {
            tokio::task::yield_now().await;
        }
    })
    .await;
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
    let leaders_route = Arc::clone(&leader_calls);
    let router = Router::new().fallback(move |request: HttpRequest| {
        let decides = Arc::clone(&decides_route);
        let watches = Arc::clone(&watches_route);
        let leader_calls = Arc::clone(&leaders_route);
        let behavior = Arc::clone(&behavior);
        async move {
            let path = request.uri().path();
            if path.ends_with("/Leader") {
                let turn = leader_calls.fetch_add(1, Ordering::SeqCst);
                let info = leader_for(turn);
                if turn > 0 {
                    match behavior.as_ref() {
                        DialBehavior::PrimaryFailsExtraStalls => std::future::pending::<()>().await,
                        DialBehavior::SlowExtra {
                            extra_seen,
                            release_extra,
                            ..
                        } => {
                            extra_seen.notify_one();
                            release_extra.notified().await;
                        }
                        DialBehavior::LimitedPermits { .. } | DialBehavior::Normal => {}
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
                if let DialBehavior::SlowExtra { frames, .. } = behavior.as_ref() {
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
                        DialBehavior::PrimaryFailsExtraStalls => {
                            return Status::unavailable("primary down").into_http::<Body>();
                        }
                        DialBehavior::LimitedPermits {
                            before_primary_reserved,
                            ..
                        } => {
                            before_primary_reserved
                                .store(decides.load(Ordering::SeqCst), Ordering::SeqCst);
                        }
                        DialBehavior::SlowExtra { .. } | DialBehavior::Normal => {}
                    }
                }
                if let DialBehavior::LimitedPermits { cap, .. } = behavior.as_ref() {
                    if lane > u64::try_from(*cap).expect("cap fits u64") {
                        return Status::resource_exhausted("stream cap reached")
                            .into_http::<Body>();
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
        leader_calls,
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
    wait_lanes(keeper.link(), 4).await;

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
    wait_count(&stepped_down.leader_calls, 2).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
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
    wait_count(&split.leader_calls, 2).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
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
    wait_count(&stale_extra.leader_calls, 2).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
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
    wait_lanes(&link, 4).await;
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        4
    );
    assert_eq!(anonymous.conns.load(Ordering::SeqCst), 2);
    assert_eq!(anonymous.decides.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn extra_decide_higher_term_persists_floor_and_ends_stale_session() {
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
    within(link.redial(endpoint, GATEWAY))
        .await
        .expect("primary starts before background extra dial checks term");
    within(link.closed()).await;
    assert!(
        matches!(
            link.ended().as_deref(),
            Some(Error::NotLeader(addr)) if addr == "127.0.0.1:9999"
        ),
        "{:?}",
        link.ended()
    );
    assert_eq!(link.term_floor(), WELCOME_TERM + 1);
    assert!(!link.stands());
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
    within(link.redial(endpoint, GATEWAY))
        .await
        .expect("primary starts before background extra dial checks reelected term");
    within(link.closed()).await;
    assert!(
        matches!(
            link.ended().as_deref(),
            Some(Error::NotLeader(addr)) if addr == "127.0.0.1:9998"
        ),
        "{:?}",
        link.ended()
    );
    assert_eq!(link.term_floor(), WELCOME_TERM + 1);
    assert!(!link.stands());
}

#[tokio::test]
async fn primary_failure_does_not_dial_extra_and_redial_cancels_in_flight_expansion() {
    let leader = |_: usize| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    };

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
        .expect_err("primary failure returns without spawning extra dial");
    assert!(matches!(err, Error::Status(_)), "{err:?}");
    assert_eq!(primary_fail.leader_calls.load(Ordering::SeqCst), 1);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_ready());

    let extra_seen = Arc::new(Notify::new());
    let release_extra = Arc::new(Notify::new());
    let (frames_tx, _frames_rx) = mpsc::unbounded_channel();
    let slow_server = start_dial_server(
        5,
        "ctrl-1",
        256,
        leader,
        DialBehavior::SlowExtra {
            extra_seen: Arc::clone(&extra_seen),
            release_extra: Arc::clone(&release_extra),
            frames: frames_tx,
        },
    )
    .await;
    let single_server = start_stream_limited_server(5, "ctrl-1", 1, leader).await;

    let link = Link::idle();
    let ep1 = Endpoint::from_shared(format!("http://{}", slow_server.address)).expect("URI");
    within(link.redial(ep1, GATEWAY))
        .await
        .expect("primary starts immediately");
    within(extra_seen.notified()).await;

    let ep2 = Endpoint::from_shared(format!("http://{}", single_server.address)).expect("URI");
    within(link.redial(ep2, GATEWAY))
        .await
        .expect("redial replaces session and cancels in-flight expansion");
    release_extra.notify_one();
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn slow_failover_sends_nine_point_five_second_completion_and_still_expands_lanes() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(completed(1));
    advance(Duration::from_millis(9_500)).await;
    tokio::time::resume();

    let extra_seen = Arc::new(Notify::new());
    let release_extra = Arc::new(Notify::new());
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
        DialBehavior::SlowExtra {
            extra_seen: Arc::clone(&extra_seen),
            release_extra: Arc::clone(&release_extra),
            frames: frames_tx,
        },
    )
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", server.address)).expect("URI");
    within(link.redial(endpoint, GATEWAY))
        .await
        .expect("redial starts primary immediately without waiting for extra connection");
    assert!(link.stands());

    let first = within(frames_rx.recv()).await.expect("hello frame");
    assert!(matches!(first.frame, Some(gateway_frame::Frame::Hello(_))));
    let report = within(frames_rx.recv()).await.expect("completion frame");
    assert_eq!(report.frame, Some(completed(1)));

    within(extra_seen.notified()).await;
    release_extra.notify_one();
    wait_lanes(&link, 4).await;
    assert_eq!(
        link.shared.state().open.as_ref().expect("open").lanes.len(),
        4
    );
    assert_eq!(server.decides.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn stalled_extra_connection_does_not_delay_held_ticket_wakeup_or_turn() {
    let link = Link::idle();
    let waiter = Waiter::for_test((Instant::now() + Duration::from_secs(1)).into_std());
    link.file_waiter(42, &waiter);

    let extra_seen = Arc::new(Notify::new());
    let release_extra = Arc::new(Notify::new());
    let (frames_tx, _frames_rx) = mpsc::unbounded_channel();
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
        DialBehavior::SlowExtra {
            extra_seen: Arc::clone(&extra_seen),
            release_extra: Arc::clone(&release_extra),
            frames: frames_tx,
        },
    )
    .await;
    let endpoint = Endpoint::from_shared(format!("http://{}", server.address)).expect("URI");
    let started = Instant::now();
    within(link.redial(endpoint, GATEWAY))
        .await
        .expect("primary starts while extra Leader is stalled");
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "primary redial must not block on stalled extra Leader"
    );
    assert!(link.stands());
    assert!(
        !waiter.mark_turned(),
        "asks_again must wake filed waiter immediately upon primary start"
    );
    let (dec, _) = within(link.ask(request(1), WAIT))
        .await
        .expect("primary lane answers asks while extra dial is stalled");
    assert_eq!(dec.leases[0].id, 1);
    within(extra_seen.notified()).await;
}

#[tokio::test]
async fn primary_decide_reserves_permit_before_optional_extra_decide_streams() {
    let leader = |_: usize| LeaderInfo {
        controller_id: "ctrl-1".to_owned(),
        is_leader: true,
        term: WELCOME_TERM,
        protocol_max: 3,
        ..LeaderInfo::default()
    };

    for (cap, expected_lanes, expect_extra) in [(3usize, 3usize, true), (1usize, 1usize, false)] {
        let seen_before = Arc::new(AtomicUsize::new(0));
        let server = start_dial_server(
            5,
            "ctrl-1",
            256,
            leader,
            DialBehavior::LimitedPermits {
                cap,
                before_primary_reserved: Arc::clone(&seen_before),
            },
        )
        .await;
        let endpoint = Endpoint::from_shared(format!("http://{}", server.address)).expect("URI");
        let link = Link::idle();
        within(link.redial(endpoint, GATEWAY))
            .await
            .expect("dial succeeds without extras stealing primary permit");
        assert_eq!(seen_before.load(Ordering::SeqCst), 1);
        if expected_lanes > 1 {
            wait_lanes(&link, expected_lanes).await;
        } else {
            wait_count(&server.decides, 4).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(link.stands());
        {
            let state = link.shared.state();
            let open = state.open.as_ref().expect("open session");
            assert_eq!(open.lanes.len(), expected_lanes);
            assert_eq!(open.extra_stub.is_some(), expect_extra);
        }
        let (dec, _) = within(link.ask(request(1), WAIT))
            .await
            .expect("ask answered");
        assert!(!dec.leases.is_empty());
    }
}

fn request_u32(id: u32) -> DecideRequest {
    DecideRequest {
        request_id: id.to_be_bytes().to_vec(),
        ..DecideRequest::default()
    }
}

#[tokio::test(start_paused = true)]
async fn lost_unanswered_queue_replies_retain_turn_capacity_past_dispatch_ttl() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let waiter = Waiter::for_test((Instant::now() + Duration::from_secs(60)).into_std());
    shared.file_waiter(999_001, &waiter);

    let mut pending = Vec::with_capacity(1_025);
    for id in 1..=1_025u32 {
        pending.push(
            shared
                .begin(request_u32(id), None, 0)
                .expect("unanswered ask queued on 4-lane session"),
        );
    }

    let mut s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    drop(pending);
    let hello = within(s1.reports.next()).await.expect("hello sent");
    let Some(gateway_frame::Frame::Hello(body)) = hello.frame else {
        panic!("expected Hello frame, got {hello:?}");
    };
    assert!(!body.resume, "filed waiter keeps Hello.resume false");

    // Advance past DISPATCH_TTL so granted-turn prev_windows expires while lost unanswered
    // requests with 30-second waits can still receive their first turns.
    advance(DISPATCH_TTL + Duration::from_secs(1)).await;
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS + 1_025);

    for (i, chunk) in (1..=2_049u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s1.number,
            WELCOME_TERM + 10 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), TURNS + 1_025);

    read_turns(shared, s1.number, WELCOME_TERM + 20, vec![99_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s1.end().await;

    // Without holds_nothing, lost capacity expires after LOST_TICKET_KEPT.
    let s2 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 30);
    advance(LOST_TICKET_KEPT).await;
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS);
    s2.end().await;

    // With holds_nothing (no filed/unfiled tickets, no leases/pins), a welcomed Hello clears lost
    // capacity immediately.
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let mut pending = Vec::with_capacity(1_025);
    for id in 1..=1_025u32 {
        pending.push(
            shared
                .begin(request_u32(id), None, 0)
                .expect("unanswered ask queued"),
        );
    }
    let mut s1 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    drop(pending);
    let hello = within(s1.reports.next()).await.expect("hello sent");
    let Some(gateway_frame::Frame::Hello(body)) = hello.frame else {
        panic!("expected Hello frame, got {hello:?}");
    };
    assert!(body.resume && body.lease_count == 0 && body.pin_count == 0);
    advance(DISPATCH_TTL).await;
    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS);
    s1.end().await;
}

#[tokio::test(start_paused = true)]
async fn two_quick_four_lane_disconnects_accumulate_replay_allowances_up_to_unanswered() {
    let link = Link::idle();
    let shared = &link.shared;
    let waiter = Waiter::for_test((Instant::now() + Duration::from_secs(60)).into_std());
    shared.file_waiter(999_001, &waiter);

    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let mut p0 = Vec::with_capacity(3_072);
    for id in 1..=3_072u32 {
        p0.push(shared.begin(request_u32(id), None, 0).expect("s0 ask"));
    }
    advance(Duration::from_secs(1)).await;

    let s1 = start_lanes(shared, 4, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    drop(p0);
    let mut p1 = Vec::with_capacity(3_072);
    for id in 10_001..=13_072u32 {
        p1.push(shared.begin(request_u32(id), None, 0).expect("s1 ask"));
    }
    advance(Duration::from_secs(1)).await;

    let s2 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 20);
    s1.end().await;
    drop(p1);

    assert_eq!(shared.state().turn_limit(Instant::now()), TURNS + 8 * TURNS);
    for (i, chunk) in (1..=6_144u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s2.number,
            WELCOME_TERM + 20 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 6_144);
    s2.end().await;

    // Pure granted-turn replay windows also accumulate across two quick disconnects and cap at
    // UNANSWERED.
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    advance(Duration::from_secs(1)).await;
    let s1 = start_lanes(shared, 4, 1_024, WELCOME_TERM + 10);
    s0.end().await;
    advance(Duration::from_secs(1)).await;
    let s2 = start_lanes(shared, 1, 1_024, WELCOME_TERM + 20);
    s1.end().await;
    assert_eq!(shared.state().turn_limit(Instant::now()), 9 * TURNS);
    for (i, chunk) in (1..=6_144u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s2.number,
            WELCOME_TERM + 20 + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 6_144);

    // Additional quick disconnects saturate at UNANSWERED and never grow unbounded.
    let mut prev_s = s2;
    for step in 0..20u64 {
        let next = start_lanes(shared, 4, 1_024, WELCOME_TERM + 40 + step);
        prev_s.end().await;
        prev_s = next;
    }
    assert_eq!(shared.state().turn_limit(Instant::now()), UNANSWERED);
    assert!(shared.state().prev_windows.len() <= UNANSWERED / TURNS);
    prev_s.end().await;
}

#[tokio::test(start_paused = true)]
async fn unfiled_evictions_counted_separately_from_retained_ids_up_to_unanswered() {
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    let expiry = now + TICKET_KEPT + Duration::from_secs(30);
    {
        let mut state = shared.state();
        for id in 1..=4_224u64 {
            state.answered(id, expiry, now);
        }
        assert_eq!(state.unfiled_ids.len(), 4 * TURNS);
        assert_eq!(state.unfiled_until.map(|(n, _)| n), Some(128));
        assert_eq!(state.turn_limit(now), 8_320);
    }

    for (i, chunk) in (1..=8_320u64).collect::<Vec<_>>().chunks(TURNS).enumerate() {
        read_turns(
            shared,
            s0.number,
            WELCOME_TERM + u64::try_from(i).expect("idx"),
            chunk.to_vec(),
        );
    }
    assert!(link.stands());
    assert_eq!(shared.state().turned.len(), 8_320);

    read_turns(shared, s0.number, WELCOME_TERM + 20, vec![99_999]);
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    s0.end().await;

    // Live eviction counter and turn_limit stay bounded by UNANSWERED.
    let link = Link::idle();
    let shared = &link.shared;
    let s0 = start_lanes(shared, 4, 1_024, WELCOME_TERM);
    let now = Instant::now();
    let expiry = now + TICKET_KEPT + Duration::from_secs(30);
    {
        let mut state = shared.state();
        for id in 1..=25_000u64 {
            state.answered(id, expiry, now);
        }
        assert_eq!(state.unfiled_until.map(|(n, _)| n), Some(UNANSWERED));
        assert_eq!(state.turn_limit(now), UNANSWERED);
    }
    s0.end().await;
}
