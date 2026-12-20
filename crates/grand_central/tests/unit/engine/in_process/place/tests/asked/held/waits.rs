//! The wait of an ask that states a ticket, a queue that comes late or that
//! nobody places, and a kept ticket's longest wait.

use super::*;

/// An ask that states a ticket waits for its answer as long as the ticket
/// has left, whatever shorter wait its host states, and its frame states
/// that wait. So an answer that comes behind the host's own wait is
/// taken: a turn's pick is not lost to it. A first ask waits its host's
/// wait and no longer.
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

/// A queue that comes behind its ask's wait is not taken. The link gives
/// its ticket up by name, as it gives a late pick's lease back: the
/// ticket would keep its place at the controller with no request on it.
/// A ticket that a request of the host holds is said no word of: that
/// request asks again with it.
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

    // The asker of a held ticket left ahead of the ticket's queue again.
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

/// An answer that is read and let go unplaced gives its queue's ticket up
/// by name: a queue bears no lease, and the ticket would keep its place
/// at the controller with no request on it. The ticket's own queue again,
/// let go by a request that holds the ticket, says no word: that
/// request's hold ends the ticket.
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

/// A queue's ticket given up before it was filed is let go at the link
/// too: one that came behind its ask's wait, and one read and let go
/// unplaced. A turn that crosses either word takes no place among the
/// turns the link keeps. So the link keeps 1,024 other turns behind both.
#[tokio::test(start_paused = true)]
async fn a_turn_of_a_queue_given_up_late_or_unplaced_takes_no_place() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (late, unplaced) = (TICKET, TICKET + 1);

    // A queue behind its ask's wait: the link gives its ticket up.
    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    peer.requests.next().await.expect("the ask went out");
    let placement = asked.place(&request).expect("the host's engine decides");
    peer.answer(1, host.link.term_floor(), queued(late));
    let gone = given_up(late, Reason::LateDecision);
    assert_eq!(report(&mut peer).await, gone);
    drop(placement);

    // A queue read and let go unplaced: its guard gives the ticket up.
    let (_, asked) = host.asked(&mut peer, &request, queued(unplaced)).await;
    drop(asked);
    let gone = given_up(unplaced, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, gone);

    turned(&host, &peer, &[late, unplaced]).await;
    let others: Vec<u64> = (TICKET + 2..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    assert!(host.link.stands(), "neither turn took a place");
}

/// A kept ticket's longest wait runs on, from the request's first
/// answer. Past it the host refuses the request and gives the ticket up
/// by name, whatever time its last ask named.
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
