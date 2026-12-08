//! The link's room: a ticket of the host's own whose ask found its stream
//! with no credit asks again when its controller grants credit.

use super::*;

/// The id of a case's second request: one byte, as the peer answers it.
const NEXT: &str = "\u{2}";
/// The id of the request whose ask spends the stream's one credit.
const OTHER: &str = "\u{9}";

/// An engine whose own admission holds a request five seconds at the most
/// ([`holding`]): longer than the second an ask with no answer pauses.
fn patient() -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(5_000);
    holds(document)
}

/// A host of [`patient`] whose stream's one credit went to an ask that
/// gets no answer.
async fn spent(peer: &mut Peer) -> Host {
    peer.read_hello().await;
    let host = Host::of(patient(), 2, peer);
    let other = PlaceRequest {
        request_id: Some(OTHER),
        ..host.request()
    };
    assert_eq!(host.frame(peer, &other).ticket, None, "a first ask");
    host
}

/// The grant of `window` credits, as the host's controller writes it.
fn grant(host: &Host, peer: &Peer, window: u32) {
    let credit = Answer::Credit(proto::Credit { window });
    peer.answer(0, host.link.term_floor(), credit);
}

/// The host's own ticket for `request`, whose ask found the stream with no
/// credit: nothing was sent.
async fn roomless(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let asked = host.ask(request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let own = kept_by(asked.place(request));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");
    let unsent = poll(pin!(peer.requests.next())).is_pending();
    assert!(unsent, "nothing was sent");
    own
}

/// An ask that its stream has no credit for is not sent, and its request
/// waits on a ticket of the host's own. The link's room is the word: the
/// wait ends as a turn does when the controller grants credit, with no
/// second gone by, and the ask that follows leaves.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_asks_again_as_soon_as_its_link_has_room() {
    let mut peer = Peer::speaking(1, 3);
    let host = spent(&mut peer).await;
    let own = roomless(&host, &mut peer, &host.request()).await;
    let began = tokio::time::Instant::now();
    let mut turn = pin!(host.engine.turn(own));
    assert!(poll(turn.as_mut()).is_pending(), "the link has no room");
    grant(&host, &peer, 1);
    assert_eq!(turn.await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited < Duration::from_secs(1), "at the grant: {waited:?}");
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, None, "its ask leaves, and states no ticket");
}

/// A grant tells one waiting request for each credit it brings, the
/// lowest number first. The request past the room hears no word, and asks
/// again a second on, as before.
#[tokio::test(start_paused = true)]
async fn a_grant_tells_one_waiting_request_a_credit_the_lowest_number_first() {
    let mut peer = Peer::speaking(1, 3);
    let host = spent(&mut peer).await;
    let next = PlaceRequest {
        request_id: Some(NEXT),
        ..host.request()
    };
    let began = tokio::time::Instant::now();
    let older = roomless(&host, &mut peer, &host.request()).await;
    let newer = roomless(&host, &mut peer, &next).await;
    assert!(older.id < newer.id, "the mint numbers them in their order");
    let mut first = pin!(host.engine.turn(older));
    let mut second = pin!(host.engine.turn(newer));
    assert!(poll(first.as_mut()).is_pending(), "the link has no room");
    assert!(poll(second.as_mut()).is_pending(), "the link has no room");
    grant(&host, &peer, 1);
    assert_eq!(first.await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited < Duration::from_secs(1), "at the grant: {waited:?}");
    assert!(poll(second.as_mut()).is_pending(), "one credit, one word");
    assert_eq!(second.await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited >= Duration::from_secs(1), "a second on: {waited:?}");
}

/// Room that comes between an ask and its wait is not lost: the ticket
/// that files behind the grant is told at its filing.
#[tokio::test(start_paused = true)]
async fn room_granted_ahead_of_the_wait_ends_it_at_once() {
    let mut peer = Peer::speaking(1, 3);
    let host = spent(&mut peer).await;
    let request = host.request();
    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    grant(&host, &peer, 1);
    // The link's reader takes the grant.
    sleep(Duration::from_millis(1)).await;
    let began = tokio::time::Instant::now();
    let own = kept_by(asked.place(&request));
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited < Duration::from_secs(1), "at its filing: {waited:?}");
}

/// A waiting request that hears of no room asks again a second on, as an
/// ask that named no time does.
#[tokio::test(start_paused = true)]
async fn an_own_ticket_that_hears_of_no_room_asks_again_a_second_on() {
    let mut peer = Peer::speaking(1, 3);
    let host = spent(&mut peer).await;
    let own = roomless(&host, &mut peer, &host.request()).await;
    asks_again_a_second_on(&host, own).await;
}

/// A grant says no word to a ticket that a controller issued: that
/// controller tells the ticket's turn, and its request asks again a second
/// on.
#[tokio::test(start_paused = true)]
async fn a_controllers_ticket_hears_no_word_of_a_grant() {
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
    let began = tokio::time::Instant::now();
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "its pause runs");
    grant(&host, &peer, 1);
    // The link's reader takes the grant.
    sleep(Duration::from_millis(1)).await;
    assert!(poll(turn.as_mut()).is_pending(), "no word of the grant");
    assert_eq!(turn.await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited >= Duration::from_secs(1), "a second on: {waited:?}");
}

/// A refusal that names its retry time takes a waiting ticket out of the
/// link's room. The request past a grant's room asks with the credit that
/// grant brought, and its controller refuses it with a time: a later grant
/// ends no wait of it, and it asks again at that time.
#[tokio::test(start_paused = true)]
async fn a_grant_ends_no_wait_that_a_refusal_timed() {
    let mut peer = Peer::speaking(1, 3);
    let host = spent(&mut peer).await;
    let next = PlaceRequest {
        request_id: Some(NEXT),
        ..host.request()
    };
    let older = roomless(&host, &mut peer, &host.request()).await;
    let newer = roomless(&host, &mut peer, &next).await;
    grant(&host, &peer, 1);
    // The older ticket takes the grant's one word, and leaves its credit.
    assert_eq!(host.engine.turn(older).await, Turn::Now);
    // The newer request asks with its second still running. That second's
    // end changes nothing in the link's room, and the wait below is this
    // case's one wait by the clock ([`asks_again_a_second_on`]).
    let again = PlaceRequest {
        ticket: Some(newer),
        ..next
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, None, "its ask leaves, and states no ticket");
    let kept = kept_by(asked.place(&again));
    let began = tokio::time::Instant::now();
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "the named time runs");
    grant(&host, &peer, 1);
    // The link's reader takes the grant.
    sleep(Duration::from_millis(1)).await;
    assert!(poll(turn.as_mut()).is_pending(), "no word of the grant");
    assert_eq!(turn.await, Turn::Now);
    let waited = began.elapsed();
    assert!(waited >= Duration::from_secs(2), "its time: {waited:?}");
}
