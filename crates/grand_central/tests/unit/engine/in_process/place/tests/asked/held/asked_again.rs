//! An ask made again with no turn told: behind no answer, at a session that
//! stands and under a hold; and the wait of a ticket answered or asked again.

use super::*;

#[tokio::test(start_paused = true)]
async fn a_kept_ask_has_one_round_trip_even_when_its_answer_is_taken_later() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending());
    peer.requests.next().await.expect("the first frame");
    let asked = timeout(PATIENCE, ask).await.expect("the first wait ends");
    let first = asked.heard();
    let ticket = kept_by(asked.place(&request));

    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let resumed = host.ask(&again).await;
    assert_eq!([first, resumed.heard()], [Some(false), None]);
    assert!(poll(pin!(peer.requests.next())).is_pending());
    let placement = resumed.place(&again).expect("the late pick is placed");
    assert_eq!(placement.profile, "controller");
}

/// An ask that states a ticket and gets no answer keeps the ticket: its
/// controller may hold it still, so the host says no word of it. The host
/// reads the ticket again, with the wait it has left. Behind a refusal
/// that names a retry time the wait ends at that time, as a turn does.
/// The ask that follows states the ticket, and its pick ends it.
#[tokio::test(start_paused = true)]
async fn a_stated_ticket_with_no_answer_is_kept_and_asked_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let retry = Duration::from_secs(2);
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET));
    assert_eq!(asked.heard(), Some(true), "Busy answers a new frame");
    let kept = kept_by(asked.place(&again));
    assert_eq!(kept.id, TICKET);
    assert!(kept.max_wait_micros <= 30_000_000, "the wait it has left");
    assert!(silent(&mut peer), "its controller may hold it still");

    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now);
    assert!((retry..LEFT).contains(&began.elapsed()), "the retry time");

    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    assert_eq!(asked.heard(), Some(true), "a new frame gets its own sample");
    asked.place(&again).expect("the pick is placed");
    assert!(
        host.engine.asked_waiter(TICKET).is_none(),
        "on file no more"
    );
}

/// A session that stands tells every ticket's waiter, as at a turn: a
/// controller that took the lead holds no ticket of the one before, and
/// would tell no turn of it. Each host asks again with its ticket, once
/// a session.
#[tokio::test(start_paused = true)]
async fn a_session_that_stands_asks_each_held_request_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let first = held(&host, &mut peer, &request, queued(TICKET)).await;
    let second = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
    let mut waits = [
        Box::pin(host.engine.turn(first)),
        Box::pin(host.engine.turn(second)),
    ];
    for wait in &mut waits {
        assert!(poll(wait.as_mut()).is_pending(), "no turn was told");
    }
    drop(peer.redial_speaking(8, 3));
    for wait in waits {
        assert_eq!(wait.await, Turn::Now, "the session that stands");
    }
    let again = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, Some(TICKET), "the ask states the ticket");
}

/// What a host does behind an ask it lent `hold` to, for a request placed
/// nowhere: the hold keeps the ticket the ask left
/// ([`RequestHold::keep`]), and the host waits on it
/// ([`RequestHold::turn`]).
fn waits_on(
    host: &Host,
    hold: RequestHold,
    answered: Result<Placement<'_>, Unplaced>,
) -> std::pin::Pin<Box<impl Future<Output = Result<RequestHold, Turn>>>> {
    let miss = answered.map(|_| ()).expect_err("the request is held");
    RequestHold::keep(Some(&hold), host.engine, &miss);
    Box::pin(hold.turn().expect("the request waits"))
}

/// The hold a host lends its asks keeps the ticket an ask states, where
/// the answer bears that ticket's own number again: the ask had no
/// answer, and its controller queued the request again at a session that
/// stands. A hold gives up no ticket whose number it keeps. Its
/// controller reads no word of the ticket, the ticket stays on file, and
/// the host's wait on it is pending. The wait let go gives it up, once.
#[tokio::test(start_paused = true)]
async fn a_hold_keeps_the_ticket_that_its_asks_answer_bears_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET)).await;
    let mut wait = waits_on(&host, RequestHold::default(), asked.place(&request));
    assert!(poll(wait.as_mut()).is_pending(), "no turn was told");
    turned(&host, &peer, &[TICKET]).await;
    let hold = wait.await.expect("its turn came");

    // No answer: the request keeps the ticket, under its own number.
    let again = PlaceRequest {
        ticket: hold.stated(),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    let mut wait = waits_on(&host, hold, asked.place(&again));
    assert!(poll(wait.as_mut()).is_pending(), "it waits on its ticket");
    assert!(silent(&mut peer), "no word of a ticket the hold keeps");
    assert!(host.engine.asked_waiter(TICKET).is_some(), "on file");

    // A session that stands ends the wait as a turn does, and its
    // controller queues the request again under the ticket's number.
    drop(peer.redial_speaking(8, 3));
    peer.read_hello().await;
    let hold = wait.await.expect("the session that stands");
    let again = PlaceRequest {
        ticket: hold.stated(),
        ..host.request()
    };
    let told = queued(TICKET);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    let mut wait = waits_on(&host, hold, asked.place(&again));
    assert!(poll(wait.as_mut()).is_pending(), "it waits again");
    assert!(silent(&mut peer), "no word of a ticket the hold keeps");
    assert!(host.engine.asked_waiter(TICKET).is_some(), "on file");

    drop(wait);
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert!(silent(&mut peer), "one word of the ticket");
}

/// A ticket answered again waits again: its host is handed a new waiter,
/// so the turn that ended the first wait is told no second time. The
/// ticket keeps the deadline it had, whatever wait the queue states: a
/// request's wait runs from its first answer.
#[tokio::test(start_paused = true)]
async fn a_ticket_answered_again_waits_again_to_the_deadline_it_had() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let first = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(host.engine.turn(first).await, Turn::Now);

    let again = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let longer = queued_for(TICKET, 4 * LEFT);
    let second = held(&host, &mut peer, &again, longer).await;
    assert_eq!(second.id, TICKET);
    assert!(silent(&mut peer), "the ticket stands at its controller");
    let began = tokio::time::Instant::now();
    let mut turn = pin!(host.engine.turn(second));
    assert!(poll(turn.as_mut()).is_pending(), "it waits again");
    let ended = turn.await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < 2 * LEFT, "the deadline it had");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
}

/// An ask that finds no session keeps its ticket for the next one. The
/// wait ends where a session stands, and at once where one stood between
/// the ask and its second half.
#[tokio::test(start_paused = true)]
async fn a_ticket_asked_with_no_session_waits_for_the_next_one() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    peer.end_session().await;
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    let kept = kept_by(asked.place(&again));
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "no session stands");
    drop(peer.redial_speaking(8, 3));
    assert_eq!(turn.await, Turn::Now, "the session that stands");

    peer.end_session().await;
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    drop(peer.redial_speaking(8, 3));
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "a session stood by then");
}

/// A session that stands between a refusal and its second half is lost to
/// no request. The wait before that ask had ended, so the link keeps the
/// session's word with the ticket, and the wait behind the refusal ends
/// at once. The host asks the new session with its ticket, whatever retry
/// time the refusal named: one past the ticket's own wait here.
#[tokio::test(start_paused = true)]
async fn a_session_that_stood_behind_a_refusal_ends_the_next_wait_at_once() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);

    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 60_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    drop(peer.redial_speaking(8, 3));
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "a session stood behind the refusal");

    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, Some(TICKET), "the ask states the ticket");
}

/// Whether the hello that opens the peer's session says that it states
/// all its link holds (`Hello.resume`).
async fn says_all(peer: &mut Peer) -> bool {
    match report(peer).await {
        Frame::Hello(hello) => hello.resume,
        other => panic!("the first frame is the hello: {other:?}"),
    }
}

/// A hello says that it states all its link holds only where no request
/// of the host waits on a ticket. A hello counts no ticket, and behind
/// that word its controller drops the tickets it holds of the gateway:
/// said over a held request, the word would cost that request its place.
/// A link that holds nothing says it. With a request on a ticket the next
/// session's hello says none, and the one after the host gave the ticket
/// up says it again.
#[tokio::test(start_paused = true)]
async fn a_hello_states_all_only_where_no_request_waits_on_a_ticket() {
    let mut peer = Peer::speaking(8, 3);
    assert!(says_all(&mut peer).await, "a link that holds nothing");
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;

    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(!says_all(&mut peer).await, "a request waits on a ticket");

    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(says_all(&mut peer).await, "the host gave the ticket up");
}

/// A request has its queue's ticket from the read of the answer, ahead of
/// the second half of its call. A session that ends and opens again
/// between the two halves says no such word in its hello: said there, it
/// would have the controller drop the ticket that the second half files
/// its waiter under. The second half then holds the request on that
/// ticket. An asker that leaves between the halves gives its ticket up,
/// and the hello behind that says the word again. A session that opens
/// behind the queue's own wait says no word either, while the asker has
/// not placed its answer: its controller can hold the ticket still.
#[tokio::test(start_paused = true)]
async fn a_hello_between_the_two_halves_of_an_ask_says_no_word_over_its_queue() {
    let mut peer = Peer::speaking(8, 3);
    assert!(says_all(&mut peer).await, "a link that holds nothing");
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();

    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET)).await;
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(!says_all(&mut peer).await, "its queue is not placed yet");
    let answered = asked.place(&request).map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host holds requests: {answered:?}");
    };
    assert_eq!(ticket.id, TICKET, "the ticket its controller kept");
    host.engine.give_up(ticket, ReleaseReason::ClientGone);

    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET + 1)).await;
    drop(asked);
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(says_all(&mut peer).await, "its asker gave the ticket up");

    // Behind the queue's own wait too: a turn told inside that wait
    // stands at the controller still.
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET + 2)).await;
    tokio::time::advance(LEFT).await;
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(!says_all(&mut peer).await, "its turn may stand still");
    drop(asked);
}
