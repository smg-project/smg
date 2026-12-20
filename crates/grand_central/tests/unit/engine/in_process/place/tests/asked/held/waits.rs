use super::*;

#[tokio::test(start_paused = true)]
async fn an_ask_that_states_a_ticket_waits_as_long_as_the_ticket_has_left() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let budget = |sent: &proto::DecideRequest| {
        let facts = sent.facts.as_ref().expect("the request's facts");
        Duration::from_micros(facts.budget_micros.into())
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    let stated = budget(&sent);
    assert!(stated > WAIT && stated <= LEFT, "the ticket's: {stated:?}");
    tokio::time::advance(10 * WAIT).await;
    assert!(poll(ask.as_mut()).is_pending(), "behind its host's wait");
    let told = pick_of(&[host.rows[1]]);
    peer.answer(1, host.link.term_floor(), told);
    let asked = timeout(PATIENCE, ask).await.expect("the answer is taken");
    asked.place(&again).expect("the pick is placed");

    let first = host.frame(&mut peer, &host.request());
    assert_eq!(budget(&first), WAIT, "a first ask waits its host's wait");
}

#[tokio::test(start_paused = true)]
async fn a_late_queue_is_given_up_but_for_a_ticket_its_request_holds() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    peer.requests.next().await.expect("the ask went out");
    let placement = asked.place(&request).expect("the host's engine decides");
    peer.answer(1, host.link.term_floor(), queued(TICKET));
    let gone = given_up(TICKET, Reason::LateDecision);
    assert_eq!(report(&mut peer).await, gone);
    drop(placement);

    let held_one = TICKET + 1;
    let ticket = held(&host, &mut peer, &request, queued(held_one)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &again).ticket, Some(held_one));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, queued(held_one));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the ticket is its request's still");
}

#[tokio::test(start_paused = true)]
async fn a_queue_let_go_unplaced_gives_its_ticket_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET)).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));

    let held_one = TICKET + 1;
    let ticket = held(&host, &mut peer, &request, queued(held_one)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(held_one)).await;
    drop(asked);
    assert!(silent(&mut peer), "the request's own hold ends it");
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    let gone = given_up(held_one, Reason::ClientGone);
    assert_eq!(report(&mut peer).await, gone);
}

#[tokio::test(start_paused = true)]
async fn a_turn_of_a_queue_given_up_late_or_unplaced_takes_no_place() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (late, unplaced) = (TICKET, TICKET + 1);

    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    peer.requests.next().await.expect("the ask went out");
    let placement = asked.place(&request).expect("the host's engine decides");
    peer.answer(1, host.link.term_floor(), queued(late));
    let gone = given_up(late, Reason::LateDecision);
    assert_eq!(report(&mut peer).await, gone);
    drop(placement);

    let (_, asked) = host.asked(&mut peer, &request, queued(unplaced)).await;
    drop(asked);
    let gone = given_up(unplaced, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, gone);

    turned(&host, &peer, &[late, unplaced]).await;
    let others: Vec<u64> = (TICKET + 2..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    assert!(host.link.stands(), "neither turn took a place");
}

#[tokio::test(start_paused = true)]
async fn a_kept_ticket_ends_at_its_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: u32::MAX,
        ..proto::Busy::default()
    });
    let (_, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    let kept = kept_by(asked.place(&again));
    let began = tokio::time::Instant::now();
    let ended = host.engine.turn(kept).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < 2 * LEFT, "the wait of its first answer");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
}
