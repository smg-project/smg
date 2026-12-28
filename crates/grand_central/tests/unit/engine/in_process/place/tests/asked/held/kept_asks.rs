//! Pausing Tokio does not pause the engine's clock.

use super::*;

const IDS: [&str; 9] = [
    "\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}", "\u{7}", "\u{8}", "\u{9}",
];

pub(super) fn budget_of(sent: &proto::DecideRequest) -> Duration {
    let facts = sent.facts.as_ref().expect("the request's facts");
    Duration::from_micros(facts.budget_micros.into())
}

pub(super) fn holding_for(wait_ms: u32) -> InProcess {
    let mut document = admitting();
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(wait_ms);
    holds(document)
}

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

#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_keeps_its_first_ask_and_sends_no_second_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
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

#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_counts_its_wait_from_its_first_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let longest = Duration::from_secs(3);
    catch_up().await;
    let began = tokio::time::Instant::now();
    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let asked_by = Instant::now();
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), longest, "the admission's longest wait");
    let spent = Duration::from_millis(25);
    thread::sleep(spent);
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let filed = began.elapsed();
    let first = WAIT..=WAIT + TICK;
    assert!(first.contains(&filed), "the host's own wait: {filed:?}");
    let own = kept_by(asked.place(&request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= longest - spent, "one wait: {left:?}");
    let stood = tokio::time::Instant::now().into_std().max(Instant::now());
    let turned = turned_at(&host, own).await;
    assert!(turned <= stood + TICK, "at once: {:?}", turned - stood);

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let (waited, least) = (began.elapsed(), longest.min(filed + left));
    assert!(
        (least..=longest + TICK).contains(&waited),
        "one wait: {waited:?}"
    );
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
    // With real time left the ticket would ask again.
    thread::sleep((asked_by + longest).saturating_duration_since(Instant::now()));
    let kept = kept_by(asked.place(&again));
    let ended = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(kept).await, ended, "its own wait ends it");
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

#[tokio::test(start_paused = true)]
async fn the_links_credit_bounds_the_asks_that_tickets_keep() {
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

#[tokio::test(start_paused = true)]
async fn a_request_over_the_admissions_cap_lets_its_first_ask_go() {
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

#[tokio::test(start_paused = true)]
async fn a_kept_ask_that_is_refused_asks_again_by_a_new_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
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
    let told = Instant::now();
    let kept = kept_by(asked.place(&again));
    let filed = Instant::now();
    assert_eq!(kept.id, own.id, "the request keeps its ticket");
    let (turned, retry) = (turned_at(&host, kept).await, Duration::from_secs(2));
    assert!(
        (told + retry..=filed + retry + TICK).contains(&turned),
        "the retry time: {:?}",
        turned.saturating_duration_since(told)
    );
    let told = pick_of(&[host.rows[1]]);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let stated = budget_of(&sent);
    assert!(stated > WAIT && stated <= LEFT, "the ticket's: {stated:?}");
    asked.place(&again).expect("the pick is placed");
}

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
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Expired));
}

#[tokio::test(start_paused = true)]
async fn a_kept_asks_pick_behind_its_dispatch_deadline_is_given_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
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

const SHORT: Duration = Duration::from_secs(1);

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
    let mut next = admitting();
    next.generation = 2;
    let batch = next.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.queues[0].timeout_ms = Some(hold_ms);
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    asked
}

async fn own_shortened(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let asked = kept_then_spec(host, peer, request, 1_000).await;
    let own = kept_by(asked.place(request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= SHORT, "the later spec's wait: {left:?}");
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    own
}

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

#[tokio::test(start_paused = true)]
async fn a_ticket_with_nothing_left_at_its_mint_keeps_no_ask() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let asked = kept_then_spec(&host, &mut peer, &request, 1).await;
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
