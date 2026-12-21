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
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Expired));
}

/// Letting a timed-out ticket go and queueing `Expired` hold the link's lock together, so a
/// late retry answer returning the same ticket cannot queue `LateDecision` ahead of `Expired`.
#[tokio::test(start_paused = true)]
async fn an_expired_ticket_leaves_ahead_of_a_late_retry_for_the_same_ticket() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let Answer::Decision(late) = queued(TICKET) else {
        panic!("queued returns a decision");
    };
    let link = host.link.clone();
    let late_ran = Arc::new(AtomicBool::new(false));
    let fired = Arc::clone(&late_ran);
    let _clear = Link::on_after_lets_go(move |id| {
        assert_eq!(id, TICKET);
        fired.store(true, Ordering::Relaxed);
        link.release_late(late);
    });
    let ended = host.engine.turn(ticket).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(
        late_ran.load(Ordering::Relaxed),
        "the late retry ran behind lets_go"
    );
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET, Reason::Expired),
        "expiration leaves ahead of LateDecision"
    );
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET, Reason::LateDecision),
        "the late retry follows behind"
    );
}

/// Shutdown marks waiters closed under the file lock so concurrent cancellation sends no duplicate.
#[tokio::test(start_paused = true)]
async fn a_cancellation_racing_shutdown_releases_the_ticket_once() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let first = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let second = held(&host, &mut peer, &host.request(), queued(TICKET + 1)).await;
    let engine = host.engine;
    let first_released = Arc::new(AtomicU64::new(0));
    let seen = Arc::clone(&first_released);
    let _clear = Link::on_after_lets_go(move |id| {
        seen.store(id, Ordering::Relaxed);
        let other = if id == first.id {
            second
        } else {
            assert_eq!(id, second.id);
            first
        };
        engine.give_up(other, ReleaseReason::ClientGone);
    });
    host.engine.close_admission();
    let first_id = first_released.load(Ordering::Relaxed);
    assert!(
        first_id == first.id || first_id == second.id,
        "cancellation ran during shutdown"
    );
    let other_id = if first_id == first.id {
        second.id
    } else {
        first.id
    };
    assert_eq!(
        report(&mut peer).await,
        given_up(first_id, Reason::Abandoned),
        "first ticket leaves as abandoned"
    );
    assert_eq!(
        report(&mut peer).await,
        given_up(other_id, Reason::Abandoned),
        "other ticket leaves as abandoned alone"
    );
    assert!(silent(&mut peer), "no extra release leaves");
}

#[tokio::test(start_paused = true)]
async fn a_zero_budget_controller_queue_stays_late_across_turn_replay_and_reconnect() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);

    let first = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    turned(&host, &peer, &[TICKET]).await;
    let retry_first = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let expired_first = held(
        &host,
        &mut peer,
        &retry_first,
        queued_for(TICKET, Duration::ZERO),
    )
    .await;
    assert_eq!(
        host.engine.turn(expired_first).await,
        Turn::Waited {
            retry_after_secs: 1
        },
        "buffered turn replay must not revive a zero-budget controller ticket"
    );
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET, Reason::Expired),
        "expired ticket must release as Expired"
    );

    let second = held(&host, &mut peer, &host.request(), queued(TICKET + 1)).await;
    turned(&host, &peer, &[TICKET + 1]).await;
    let retry_second = PlaceRequest {
        ticket: Some(second),
        ..host.request()
    };
    let expired_second = held(
        &host,
        &mut peer,
        &retry_second,
        queued_for(TICKET + 1, Duration::ZERO),
    )
    .await;
    peer.end_session().await;
    drop(peer.redial_speaking(8, 3));
    peer.read_hello().await;
    assert_eq!(
        host.engine.turn(expired_second).await,
        Turn::Waited {
            retry_after_secs: 1
        },
        "reconnect asks_again must not revive a zero-budget controller ticket"
    );
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET + 1, Reason::Expired),
        "expired ticket after reconnect must release as Expired"
    );
}
