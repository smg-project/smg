//! The link's sessions: one that fails to open, one whose stream is gone, and
//! the next one's turn.

use super::*;

/// A session whose open fails, or whose dial is dropped, takes no
/// report with it and holds no wait: the line stands for the session
/// after.
#[tokio::test]
async fn a_session_that_fails_to_open_takes_no_report_from_the_line() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));

    // The dial reached a leader, and it is dropped ahead of a welcome.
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

/// A session can start with its frame stream gone: the call was reset
/// behind its welcome. Its queue refuses the waiting reports, and they
/// keep their place in the line for the session after. Its readers end
/// where that session is welcomed: the link holds no count, and the reader
/// of an ended session stays a grace period for no welcome that came.
#[tokio::test]
async fn a_session_whose_stream_is_gone_at_its_start_leaves_the_line_standing() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));
    link.queue_frame(gone(3));

    // The welcome comes for a session whose report queue has no reader.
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
    // A report made on that session waits behind them.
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

/// A redial over a session that stands lets it go, as the controller
/// does at the next hello: its waiters end, and its streams send no
/// more.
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
    // The ask and the report sat in the first session's queues: its
    // streams end ahead of them.
    assert_eq!(within(first.reports.next()).await, None);
    assert_eq!(within(first.requests.next()).await, None);
    Peer::readers_end(first.readers).await;
    peer.read_hello().await;
    link.queue_frame(gone(9));
    let said = within(peer.reports.next()).await.expect("a report");
    assert_eq!((said.seq, said.frame), (2, Some(gone(9))));

    // Until the next welcome the link says why the session ended, and
    // its floor does not fall to the dialed leader's.
    let next = seated(&link);
    assert!(matches!(link.ended().as_deref(), Some(Error::Redialed)));
    assert_eq!(link.term_floor(), WELCOME_TERM);
    drop(next);
    assert!(!link.stands());
}

/// An asker and a reader of a session can outlast it. What they do
/// then reaches nothing of the session after: not an ask under the
/// same id, not its credit, not its floor, not its end. That ask says
/// one thing of the session before it: it is sent again.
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

    // The first session's asker leaves, and its readers read on.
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

/// Two dials at once open their sessions one after the other. A later
/// dial's hello then leaves after the earlier one's welcome, and the
/// controller keeps the session the link keeps.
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
    // Each dial waits out its own answer bound: side by side they
    // would end together.
    assert!(matches!(first, Err(Error::NoAnswer { .. })), "{first:?}");
    assert!(matches!(second, Err(Error::NoAnswer { .. })), "{second:?}");
    assert_eq!(started.elapsed(), 2 * ANSWER_WAIT);
    // A dial that reached no leader let no session go.
    assert!(link.stands());
}
