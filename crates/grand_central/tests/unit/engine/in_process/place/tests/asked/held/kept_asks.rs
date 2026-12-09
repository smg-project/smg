//! The first ask the host's own ticket keeps: its one frame and its wait, the
//! link's credit, the asks let go, and what answers or ends a kept ask.

use super::*;

/// The ids of a case that states several requests: one byte each, as the
/// peer answers them.
const IDS: [&str; 9] = [
    "\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}", "\u{7}", "\u{8}", "\u{9}",
];

/// The budget the frame of an ask states.
pub(super) fn budget_of(sent: &proto::DecideRequest) -> Duration {
    let facts = sent.facts.as_ref().expect("the request's facts");
    Duration::from_micros(facts.budget_micros.into())
}

/// An engine whose own admission holds a request `wait_ms` at the most
/// ([`holding`]).
fn holding_for(wait_ms: u32) -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(wait_ms);
    holds(document)
}

/// The host's own ticket for `request`, whose first ask got no answer
/// inside the host's wait, beside the frame of that ask: the ask is out
/// still.
async fn own_keeping(
    host: &Host,
    peer: &mut Peer,
    request: &PlaceRequest<'_>,
) -> (proto::DecideRequest, Ticket) {
    let mut ask = pin!(host.ask(request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(sent.ticket, None, "a first ask states no ticket");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let own = kept_by(asked.place(request));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");
    (sent, own)
}

/// A request of a band the host's own document holds is charged once by
/// its controller. With no answer inside the host's wait the request
/// takes the ticket of the host's own, and the ticket keeps the first
/// ask. The ask that states the ticket sends no frame, which the
/// controller's limits would charge as a new arrival. It takes the first
/// frame's answer, which came behind the host's wait, and the pick is
/// placed. Nothing is given back.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_keeps_its_first_ask_and_sends_no_second_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    // The answer comes behind the host's wait.
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now, "it asks again");
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    let asked = poll(ask.as_mut());
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "a second frame is a second charge");
    let Poll::Ready(asked) = asked else {
        panic!("the first frame's answer is the request's");
    };
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    assert!(silent(&mut peer), "nothing was given back");
}

/// The first frame of a band the host's own document holds states the
/// admission's longest wait as its budget, and the request's whole wait
/// is one wait: the ticket that keeps the ask counts it from the instant
/// that frame left. Its turn comes at once. The ask that states it waits
/// for the first frame's answer to the end of that one wait, whatever
/// shorter wait its host states, and sends no frame. The ticket's own
/// wait ends it there, and an answer behind it is given back as late.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_counts_its_wait_from_its_first_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let longest = Duration::from_secs(1);
    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), longest, "the admission's longest wait");
    // The engine reads the machine's clock, which no paused runtime
    // moves: a part of the wait is spent on that clock.
    let spent = Duration::from_millis(25);
    thread::sleep(spent);
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let own = kept_by(asked.place(&request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= longest - spent, "one wait: {left:?}");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    assert!(began.elapsed() < WAIT, "at once: {:?}", began.elapsed());

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited > WAIT && waited <= longest, "one wait: {waited:?}");
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
    let kept = kept_by(asked.place(&again));
    let ended = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(kept).await, ended, "its own wait ends it");
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// The link's credit bounds the asks that are out, kept or not: it is
/// its controller's decide window. An ask with no credit sends nothing.
/// Its request takes the ticket of the host's own all the same, which
/// keeps no ask. No credit comes back here, so it asks again a second on:
/// the word of a grant has its own cases (`room`).
#[tokio::test(start_paused = true)]
async fn the_links_credit_bounds_the_asks_that_tickets_keep() {
    // A window of two: two first asks are out, and no third leaves.
    let mut peer = Peer::speaking(2, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two, three) = (of(IDS[0]), of(IDS[1]), of(IDS[2]));
    let mut first = pin!(host.ask(&one));
    let mut second = pin!(host.ask(&two));
    assert!(poll(first.as_mut()).is_pending(), "the first ask waits");
    assert!(poll(second.as_mut()).is_pending(), "the second ask waits");
    for _ in 0..2 {
        let sent = peer.requests.next().await.expect("an ask went out");
        assert_eq!(budget_of(&sent), Duration::from_secs(3));
    }
    let asked = host.ask(&three).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let own = kept_by(asked.place(&three));
    let third = poll(pin!(peer.requests.next()));
    assert!(third.is_pending(), "an ask with no credit sends nothing");
    asks_again_a_second_on(&host, own).await;
}

/// The admission's cap bounds the tickets that keep an ask. A request
/// over it is shed, and lets its first ask go: the answer that comes
/// behind it is given back as late.
#[tokio::test(start_paused = true)]
async fn a_request_over_the_admissions_cap_lets_its_first_ask_go() {
    // A window for each ask of the case.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    for id in &IDS[..8] {
        own_keeping(&host, &mut peer, &of(id)).await;
    }
    let over = of(IDS[8]);
    let mut ask = pin!(host.ask(&over));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    peer.requests.next().await.expect("the ask went out");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let full = Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&over).err(), Some(full), "over the cap");
    peer.answer(9, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// A client that leaves gives its ticket up, and the ticket lets the
/// first ask go: the answer that comes behind it is given back as late.
/// Its controller charged the request, and that charge is kept. So it is
/// where the client leaves under the ask that waits on the first frame.
#[tokio::test(start_paused = true)]
async fn a_client_that_leaves_lets_its_tickets_first_ask_go() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two) = (of(IDS[0]), of(IDS[1]));
    let pick = || pick_of(&[host.rows[1]]);
    let (_, own) = own_keeping(&host, &mut peer, &one).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert!(silent(&mut peer), "no word of the host's own ticket");
    peer.answer(1, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));

    let (_, own) = own_keeping(&host, &mut peer, &two).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..of(IDS[1])
    };
    {
        let mut ask = pin!(host.ask(&again));
        assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    }
    host.engine.give_up(own, ReleaseReason::ClientGone);
    peer.answer(2, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
}

/// A kept ask that its controller refuses asks again by a new frame, as
/// a request that kept its ticket does: at the retry time the refusal
/// names. The new frame states what the ticket has left.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_that_is_refused_asks_again_by_a_new_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    peer.answer(1, host.link.term_floor(), busy);
    let asked = timeout(PATIENCE, ask).await.expect("the refusal is read");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Busy(_))));
    let kept = kept_by(asked.place(&again));
    assert_eq!(kept.id, own.id, "the request keeps its ticket");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now, "it asks again");
    // The case's clock stands the host's wait ahead of the machine's, so
    // the wait reads that much shorter: over the second of an ask that
    // names no time, and under the ticket's own.
    let (waited, longest) = (began.elapsed(), Duration::from_secs(3));
    let (second, retry) = (Duration::from_secs(1), Duration::from_secs(2));
    assert!(
        waited > second && waited <= retry,
        "the retry time: {waited:?}"
    );
    let told = pick_of(&[host.rows[1]]);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let stated = budget_of(&sent);
    assert!(
        stated > WAIT && stated <= longest,
        "the ticket's: {stated:?}"
    );
    asked.place(&again).expect("the pick is placed");
}

/// A session that ends under a kept ask ends that ask, and the ticket
/// waits for the next session, as a ticket asked with no session does.
/// The ask that follows goes by a new frame.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_whose_session_ends_asks_again_at_the_next_session() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    peer.end_session().await;
    let asked = timeout(PATIENCE, ask).await.expect("the end ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    let kept = kept_by(asked.place(&again));
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "no session stands");
    drop(peer.redial_speaking(8, 3));
    assert_eq!(turn.await, Turn::Now, "the session that stands");
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, None, "a new frame, of no ticket");
}

/// The host's close ends a ticket that keeps its ask, and lets the ask
/// go: the answer that comes behind it is given back. A first ask behind
/// the close is shed under the close's name, and lets its ask go alike.
#[tokio::test(start_paused = true)]
async fn the_hosts_close_lets_a_tickets_first_ask_go() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two) = (of(IDS[0]), of(IDS[1]));
    let pick = || pick_of(&[host.rows[1]]);
    let (_, own) = own_keeping(&host, &mut peer, &one).await;
    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=1"), "the host's own ticket: {line}");
    peer.answer(1, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let closed = Turn::Closed {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(own).await, closed);

    let mut ask = pin!(host.ask(&two));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    peer.requests.next().await.expect("the ask went out");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let declined = Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: ADMISSION_CLOSED,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&two).err(), Some(declined));
    peer.answer(2, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// A queue that answers a kept ask takes the place of the host's own
/// ticket, as a queue answered to an ask that states that ticket does.
/// It waits no longer than the host's own ticket had left.
#[tokio::test(start_paused = true)]
async fn a_queue_that_answers_a_kept_ask_takes_the_place_of_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, queued(TICKET));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the queue is its request's still");
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the queue is read");
    let answered = asked.place(&again).map(|_| ());
    let Err(Unplaced::Held(second)) = answered else {
        panic!("the controller's ticket: {answered:?}");
    };
    assert_eq!(second.id, TICKET);
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
    let began = tokio::time::Instant::now();
    let ended = host.engine.turn(second).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < LEFT, "the wait of the host's own ticket");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
}

/// A kept ask's answer is read by the instant its frame left, as any
/// answer is: a pick's lease counts its dispatch deadline from there. A
/// pick that comes behind that deadline is not placed. Its lease is given
/// up as abandoned, and its controller keeps that charge. The ticket of
/// the host's own is counted as a turn, and the host's own engine decides
/// the request: no second frame leaves.
#[tokio::test(start_paused = true)]
async fn a_kept_asks_pick_behind_its_dispatch_deadline_is_given_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    // The engine reads the machine's clock, which no paused runtime
    // moves: the pick's span ends on that clock, behind its frame.
    let span_ms = 10;
    thread::sleep(Duration::from_millis(2 * u64::from(span_ms)));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, spanning(pick_of(&[host.rows[1]]), span_ms));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the kept answer is read");
    assert!(asked.unavailable().is_none(), "a late answer is an answer");
    let (placed, gave_up) = asked.place_saying(&again);
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let placement = placed.expect("the host's own engine decides");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
}

/// The one second the later spec of [`own_shortened`] holds a request.
const SHORT: Duration = Duration::from_secs(1);

/// The answer of a first ask whose frame stated thirty seconds and that
/// got none inside its host's wait, behind a spec that holds a request
/// `hold_ms`: the spec in force at the ticket's mint gives the ticket
/// that wait. The ask is out still.
async fn kept_then_spec<'h>(
    host: &'h Host,
    peer: &mut Peer,
    request: &PlaceRequest<'_>,
    hold_ms: u32,
) -> Asked<'h, Members> {
    let mut ask = pin!(host.ask(request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), Duration::from_secs(30), "the longer wait");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let mut next = admitting("enforce");
    next.generation = 2;
    let batch = next.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(hold_ms);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    asked
}

/// The host's own ticket of such a request behind a spec that holds a
/// request [`SHORT`]: the ticket has the shorter wait and keeps the ask,
/// and its turn has come.
async fn own_shortened(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let asked = kept_then_spec(host, peer, request, 1_000).await;
    let own = kept_by(asked.place(request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= SHORT, "the later spec's wait: {left:?}");
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    own
}

/// The ask that states the host's own ticket waits on the kept ask as
/// long as the ticket has left, and no longer. A spec that shortens the
/// admission's longest wait behind the first frame gives the ticket the
/// shorter wait, where the frame stated the longer one. The ticket's
/// wait ends the ask there, and the ticket with it. An answer behind it
/// is given back as late.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_is_waited_for_no_longer_than_its_ticket_has_left() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let began = tokio::time::Instant::now();
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited <= SHORT, "no longer than the ticket: {waited:?}");
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
    let kept = kept_by(asked.place(&again));
    let ended = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(kept).await, ended, "its own wait ends it");
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// The ticket's wait ends the ask on a kept one whatever longer wait its
/// host states, and whenever its host first polls it. The ask makes no
/// frame, which a host's wait is given to, and the ticket's time is read
/// where the call is made.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_ends_with_its_ticket_whatever_its_host_waits() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let began = tokio::time::Instant::now();
    let asking = host
        .engine
        .place_asked(&host.link, &host.objects, &again, 2 * SHORT);
    tokio::time::advance(WAIT).await;
    let asked = timeout(PATIENCE, asking).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited <= SHORT, "no longer than the ticket: {waited:?}");
}

/// The link takes no answer for a kept ask behind its ticket's wait,
/// whenever the ask's host polls it. An answer that comes behind that
/// wait, inside the time the first frame stated, is given back as late,
/// and the ask ends with none.
#[tokio::test(start_paused = true)]
async fn an_answer_behind_the_tickets_wait_is_given_back_ahead_of_a_late_poll() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asking = host.ask(&again);
    tokio::time::advance(SHORT + WAIT).await;
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let asked = timeout(PATIENCE, asking).await.expect("the ask ends");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
}

/// A ticket with nothing left at its mint keeps no ask. A later spec
/// holds a request a millisecond, and the answer came behind that wait
/// and ahead of the mint: the mint gives it back as late, and the
/// ticket's own wait ends it.
#[tokio::test(start_paused = true)]
async fn a_ticket_with_nothing_left_at_its_mint_keeps_no_ask() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let asked = kept_then_spec(&host, &mut peer, &request, 1).await;
    // The engine reads the machine's clock, which no paused runtime
    // moves: the later spec's millisecond ends on that clock.
    thread::sleep(Duration::from_millis(5));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the kept ask's answer so far");
    let own = kept_by(asked.place(&request));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let ended = host.engine.turn(own).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
}
