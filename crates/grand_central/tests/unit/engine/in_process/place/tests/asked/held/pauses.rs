//! The pause of an ask that named no time: a refusal, no credit and an id in
//! flight; and a turn told between two waits.

use super::*;

/// A refusal that names no retry time is asked again one second on. The
/// wait a host gives an ask is the budget of that ask's answer, and no
/// pace: a controller that decides nothing for a time refuses every ask
/// so, and each request it holds asks it once a second.
#[tokio::test(start_paused = true)]
async fn a_refusal_that_names_no_time_is_asked_again_a_second_on() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// An ask that its stream has no credit for is not sent. Its request
/// keeps the ticket its controller issued, and asks again one second on.
/// A ticket of the host's own asks at the link's room instead (`room`).
#[tokio::test(start_paused = true)]
async fn an_ask_with_no_credit_is_made_again_a_second_on() {
    let mut peer = Peer::speaking(1, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// An ask under an id whose answer is still due is not sent. Its request
/// keeps the ticket, and asks again one second on.
#[tokio::test(start_paused = true)]
async fn an_ask_under_an_id_in_flight_is_made_again_a_second_on() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    // The asker of this ask leaves: its id stays taken for the answer.
    assert_eq!(host.frame(&mut peer, &again).ticket, Some(TICKET));
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// A turn told between two waits is the next one's. A wait that ends with
/// no turn told leaves its waiter with the link until the answer of the
/// ask that follows files the next. The link keeps a turn that reaches it
/// in between for that one: the waiter that ended takes none. A turn kept
/// for a ticket goes with the ticket, and is told to no later one.
#[tokio::test(start_paused = true)]
async fn a_turn_told_between_two_waits_is_kept_for_the_next() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    drop(peer.redial_speaking(8, 3));
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now), "the session that stands");

    // Its controller queues the ask again, and tells the turn ahead of
    // the host's second half.
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn told between the two");

    // A second word of that turn finds a waiter that ended, and is kept.
    // The pick ends the ticket, and the kept turn with it.
    turned(&host, &peer, &[TICKET]).await;
    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    let placement = asked.place(&again).expect("the pick is placed");
    let later = held(&host, &mut peer, &request, queued(TICKET)).await;
    assert!(
        poll(pin!(host.engine.turn(later))).is_pending(),
        "a kept turn went with its ticket"
    );
    drop(placement);
}

/// A turn told between two waits stays with its ticket, whatever the link
/// keeps of tickets nobody waits on yet. The link's store of those turns
/// is full here: one more of them would end the session. The held
/// ticket's turn takes no room of that store. The session stands, and the
/// next wait reads the turn.
#[tokio::test(start_paused = true)]
async fn a_turn_told_between_two_waits_takes_no_room_of_the_early_turns() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    drop(peer.redial_speaking(8, 3));
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now), "the session that stands");

    // The turns of 1,024 tickets nobody waits on fill the link's store.
    let early: Vec<u64> = (TICKET + 1..).take(1_024).collect();
    turned(&host, &peer, &early).await;
    assert!(host.link.stands(), "the link keeps that many");
    // The held ticket's waiter ended at the session's start: its turn is
    // kept with the ticket.
    turned(&host, &peer, &[TICKET]).await;
    assert!(host.link.stands(), "its turn takes no room there");
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn told between the two");
}
