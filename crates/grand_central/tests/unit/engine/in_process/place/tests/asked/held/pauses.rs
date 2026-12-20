use super::*;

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
    assert_eq!(host.frame(&mut peer, &again).ticket, Some(TICKET));
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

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

    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn told between the two");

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

/// A turn told between two waits stays with its ticket, so it takes no room of the link's
/// early-turn store, which is full at 1,024 and ends the session on one more.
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

    let early: Vec<u64> = (TICKET + 1..).take(1_024).collect();
    turned(&host, &peer, &early).await;
    assert!(host.link.stands(), "the link keeps that many");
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
