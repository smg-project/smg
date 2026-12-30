use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;
use crate::service::proto::Turns;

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
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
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
