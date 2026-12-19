//! A held request can be asked again without a turn notification.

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

/// The controller may still hold the ticket. A stated retry time can end the wait like a turn.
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

/// Retry once per session. A new leader cannot announce turns for its predecessor's tickets.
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

fn waits_on(
    host: &Host,
    hold: RequestHold,
    answered: Result<Placement<'_>, Unplaced>,
) -> std::pin::Pin<Box<impl Future<Output = Result<RequestHold, Turn>>>> {
    let miss = answered.map(|_| ()).expect_err("the request is held");
    RequestHold::keep(Some(&hold), host.engine, &miss);
    Box::pin(hold.turn().expect("the request waits"))
}

/// Keeping the same number must not release the ticket, even when a new session queues it again.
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

/// A new waiter prevents replay of the previous turn. The deadline runs from the first answer.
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
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Expired));
}

/// If the ask found no session, reconnecting before placement ends the next wait immediately.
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

/// A session opening between refusal and placement overrides even a retry beyond the ticket's wait.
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

/// `Hello.resume` says the hello lists everything the link holds.
async fn says_all(peer: &mut Peer) -> bool {
    match report(peer).await {
        Frame::Hello(hello) => hello.resume,
        other => panic!("the first frame is the hello: {other:?}"),
    }
}

/// A hello omits tickets. Claiming a full list would make the controller drop the host's tickets.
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

/// A wait that runs out with no session leaves its word in the line. A hello that stated all
/// ahead of that word would have the controller drop the ticket as given up, and count the
/// wait that ran out nowhere.
#[tokio::test(start_paused = true)]
async fn a_hello_states_all_only_once_an_expired_tickets_word_left_the_line() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;

    peer.end_session().await;
    let ended = host.engine.turn(ticket).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    drop(peer.redial_speaking(8, 3));
    assert!(!says_all(&mut peer).await, "its word waits in the line");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Expired));

    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(says_all(&mut peer).await, "the word left the link");
}

/// The ticket counts as held from receipt of the queue, before the second half files a waiter.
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

    // A turn announced during the wait may still stand at the controller after the wait ends.
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET + 2)).await;
    tokio::time::advance(LEFT).await;
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    assert!(!says_all(&mut peer).await, "its turn may stand still");
    drop(asked);
}
