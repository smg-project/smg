//! The host's own ticket: which first ask waits on it, its cap, its word, its
//! asks again, the answer in its place, the tickets let go it stays out of,
//! and a limit's refusal under a number of the mint.

use super::*;
use crate::document::spec::TenantSpec;

/// A request of a band the host's own document holds is not placed by the
/// host where its first ask gets no answer: only its controller places
/// it. It waits on a ticket of the host's own, whatever the admission's
/// load limits read. No controller tells that ticket's turn. Behind a refusal
/// that names no time it would ask again a second on, which is the
/// admission's longest wait here: it ends there, with the admission's
/// retry hint, and no word of it crosses the wire.
#[tokio::test(start_paused = true)]
async fn a_first_ask_with_no_answer_waits_on_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let ticket = own_ticket(&host, &mut peer, &request).await;
    assert!(ticket.max_wait_micros <= 1_000_000, "the admission's wait");
    let began = tokio::time::Instant::now();
    let waited = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(ticket).await, waited);
    assert!(began.elapsed() < LEFT, "the admission's longest wait");
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(ticket).await, Turn::Now, "on file no more");
}

/// The admission's cap bounds the host's own tickets, and the host's
/// close ends them. A request over the cap is shed under the admission's
/// name, until a ticket given up frees its place. One behind the close
/// is shed under the close's name. The close's line counts the tickets
/// it ended, and the controller is told of none. Each of the two sheds is
/// the host's own answer: its page counts each once, by reason and name.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_tickets_keep_the_admissions_cap_and_end_at_its_close() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let mut waits = Vec::new();
    for _ in 0..8 {
        waits.push(own_ticket(&host, &mut peer, &request).await);
    }
    let shed = |reason, emptied_by| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: HINT,
        side: None,
    };
    let full = shed(ShedReason::FlowLimit, ADMISSION);
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(full));
    // A ticket given up frees its place under the cap.
    host.engine.give_up(waits[7], ReleaseReason::ClientGone);
    waits[7] = own_ticket(&host, &mut peer, &request).await;

    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=8"), "the host's own tickets: {line}");
    assert!(silent(&mut peer), "no word of the host's own tickets");
    let closed = Turn::Closed {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(waits[0]).await, closed);
    let declined = shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED);
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(declined));
    // The host answered both sheds itself, and counts each once.
    let sheds = [
        r#"smg_policy_sheds_total{reason="flow-limit",name="admission"} 1"#,
        r#"smg_policy_sheds_total{reason="policy-declined",name="admission-closed"} 1"#,
    ];
    assert_eq!(shed_rows(host.engine), sheds);
}

/// The host decides by itself a request its own document does not hold:
/// one of a band outside the admission's, one asked again behind a send
/// that failed, and one its host states as asked again at one attempt.
#[tokio::test(start_paused = true)]
async fn a_request_the_hosts_document_does_not_hold_is_decided_by_the_host() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let outside = PlaceRequest {
        priority: TOP + 1,
        ..host.request()
    };
    let again = PlaceRequest {
        attempt: 1,
        ..host.request()
    };
    let stated = PlaceRequest {
        asked_again: true,
        ..host.request()
    };
    for request in [outside, again, stated] {
        let placed = unanswered(&host, &mut peer, &request).await;
        let placement = placed.expect("the host's engine decides");
        assert!(host.decided_itself(&placement));
    }
}

/// Under a document that states a tenant's highest band (`tenants`) the
/// host's own ticket reads the band cut to it. A request that states a
/// band above the admission's is held as one of the band it is cut to: it
/// waits on the host's own ticket, and the host counts it once. Its frame
/// states the band as the host stated it: the controller cuts it by its
/// own document.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_reads_a_band_cut_to_its_tenants_highest() {
    let mut document = admitting("enforce");
    let highest = TenantSpec {
        max_priority: Some(TOP),
    };
    document.tenants.insert("*".to_owned(), highest);
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(engine, 2, &peer);
    let above = PlaceRequest {
        priority: TOP + 1,
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (sent, asked) = host.asked_beside(&mut peer, &above, busy, None).await;
    let stated = sent.facts.expect("the request's facts").priority;
    assert_eq!(stated, TOP + 1, "the band as the host stated it");
    let answered = asked.place(&above).map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host's own document holds the cut band: {answered:?}");
    };
    assert_ne!(ticket.id & LeaseId::OWN, 0, "a number of the host's own");
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let counted = "smg_policy_tenant_priority_cut_total 1\n";
    assert!(page.contains(counted), "counted once, by the host: {page}");
}

/// An admission under `count-only` holds no request. The host decides by
/// itself a first ask of its band that got no answer.
#[tokio::test(start_paused = true)]
async fn a_first_ask_under_a_count_only_admission_is_decided_by_the_host() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(admitting("count-only")), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
}

/// A model whose bindings do not all name the admission is the host's to
/// decide. A second binding of the model, for the bands above the
/// admission's, names none.
#[tokio::test(start_paused = true)]
async fn a_first_ask_of_a_model_whose_bindings_differ_is_decided_by_the_host() {
    let mut document = admitting("enforce");
    let mut above = document.bindings[0].clone();
    above.admission = None;
    above.matcher.priority = Some(Bounds {
        min: Some(TOP + 1),
        max: None,
    });
    document.bindings.insert(0, above);
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
}

/// The word the call reads ahead of the host's own ticket: set where
/// the host holds requests and an admission of its document holds under
/// `enforce`, and under no other document. It turns where a document is
/// put in force.
#[test]
fn the_word_on_the_hosts_own_ticket_follows_the_document_in_force() {
    let engine = holding(true);
    assert!(engine.holds_own(), "an admission under enforce");
    assert!(!holding(false).holds_own(), "no admission");
    assert!(!holds(admitting("count-only")).holds_own(), "count-only");
    // A host that holds no request takes no admission under `enforce`:
    // the validator refuses one. Its document reads the word unset.
    let mut stock = admitting("count-only");
    stock.generation = 1;
    let catalog = StageRegistry::builtin().stating_priorities();
    let stock = AppliedSpec::validate_in(&stock, &catalog, &[]);
    let stock = InProcess::new(stock.expect("the document validates"));
    assert!(!stock.holds_own(), "a host that holds no request");
    let mut next = admitting("count-only");
    next.generation = 2;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    assert!(!engine.holds_own(), "behind a document under count-only");
}

/// A controller's answer to an ask that states the host's own ticket
/// takes that ticket's place. Its queue waits no longer than the host's
/// own ticket had left, and its pick is placed. The host's own ticket is
/// on file no more in both. A host that gives its own ticket up says no
/// word to its controller.
#[tokio::test(start_paused = true)]
async fn a_controllers_answer_takes_the_place_of_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = queued(TICKET);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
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

    let own = own_ticket(&host, &mut peer, &request).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
}

/// The host's own ticket asks again as a ticket its request kept. Behind
/// a refusal that names a retry time its wait ends at that time, as a
/// turn does. The ask that follows states no ticket, and waits for its
/// answer as long as the ticket has left, whatever shorter wait its host
/// states. So a pick that comes behind the host's own wait is taken and
/// placed, and the ticket is on file no more.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_asks_again_and_takes_a_late_answer() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 500_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &request, busy, None).await;
    assert_eq!(sent.ticket, None);
    let own = kept_by(asked.place(&request));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(own).await, Turn::Now, "it asks again");
    let (waited, longest) = (began.elapsed(), Duration::from_secs(1));
    assert!(
        (WAIT..longest).contains(&waited),
        "the retry time: {waited:?}"
    );

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let budget = |sent: &proto::DecideRequest| {
        let facts = sent.facts.as_ref().expect("the request's facts");
        Duration::from_micros(facts.budget_micros.into())
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let stated = budget(&sent);
    assert!(
        stated > WAIT && stated <= longest,
        "the ticket's: {stated:?}"
    );
    tokio::time::advance(2 * WAIT).await;
    assert!(poll(ask.as_mut()).is_pending(), "behind its host's wait");
    let told = pick_of(&[host.rows[1]]);
    peer.answer(1, host.link.term_floor(), told);
    let asked = timeout(PATIENCE, ask).await.expect("the answer is taken");
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    assert!(silent(&mut peer), "no word of the host's own ticket");
}

/// The four ways a ticket of the host's own ends.
#[derive(Clone, Copy, Debug)]
enum OwnEnd {
    /// Its host gives it up.
    GivenUp,
    /// A ticket of its controller takes its place.
    Replaced,
    /// The upkeep drops it behind its longest wait.
    Swept,
    /// The host's close ends it.
    Closed,
}

/// Whether the link still remembers the controller's ticket [`TICKET`]
/// as let go, behind a ticket of the host's own that ends as `end`. The
/// link remembers 1,024 tickets it let go, and [`TICKET`] is the oldest:
/// one more would push it out. A turn that crosses its word would then
/// take a place among the 1,024 turns the link keeps, and one turn more
/// would end the session.
async fn remembered_behind(end: OwnEnd) -> bool {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    for number in (TICKET..).take(1_024) {
        host.link.lets_go(number);
    }
    let own = own_ticket(&host, &mut peer, &request).await;
    match end {
        OwnEnd::GivenUp => host.engine.give_up(own, ReleaseReason::ClientGone),
        OwnEnd::Replaced => {
            let again = PlaceRequest {
                ticket: Some(own),
                ..host.request()
            };
            held(&host, &mut peer, &again, queued(TICKET + 4_096)).await;
        }
        OwnEnd::Swept => {
            let behind = Instant::now() + LEFT + DISPATCH_TTL;
            host.engine.asked_swept(behind);
        }
        OwnEnd::Closed => {
            host.engine.close_admission();
        }
    }
    turned(&host, &peer, &[TICKET]).await;
    let others: Vec<u64> = (TICKET + 2_048..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    host.link.stands()
}

/// A ticket of the host's own takes no place among the tickets its link
/// remembers as let go, however it ends. No controller tells its turn,
/// so no turn crosses its end, and the link keeps that memory for its
/// controller's tickets: a turn that crosses the word of the oldest one
/// is kept for nobody still.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_takes_no_place_among_the_tickets_let_go() {
    let ends = [
        OwnEnd::GivenUp,
        OwnEnd::Replaced,
        OwnEnd::Swept,
        OwnEnd::Closed,
    ];
    let mut pushed_out = Vec::new();
    for end in ends {
        if !remembered_behind(end).await {
            pushed_out.push(end);
        }
    }
    assert!(
        pushed_out.is_empty(),
        "the controller's ticket is remembered no more behind: {pushed_out:?}"
    );
}

/// A limit's refusal names its amount in the cell the host lent, where
/// the host's own engine decides a request under a number of the mint.
/// The engine is handed a request made for that number, which lends the
/// host's cell as the host's own does: the host reads the amount beside
/// the typed refusal, as it does for any request it placed itself.
#[tokio::test(start_paused = true)]
async fn a_limits_refusal_under_a_number_of_the_mint_names_its_amount_in_the_hosts_cell() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // One request a minute, enforced: the first arrival takes it.
    let mut limited = admitting("enforce");
    let limit = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = limited.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(limit).expect("a limit");
    let host = Host::of(holds(limited), 2, &peer);
    // One cell of the host's, lent on every request it makes.
    let kept = Cell::new(None);
    let lending = || PlaceRequest {
        refusal_amount_kept: Some(&kept),
        ..host.request()
    };
    let request = lending();
    let stating = |ticket: Ticket| PlaceRequest {
        ticket: Some(ticket),
        ..lending()
    };
    let first = host
        .engine
        .place(&request)
        .expect("the limit's one request");
    assert_eq!(request.refusal_amount(), None, "no limit refused it");

    // The host's own ticket, then its controller's queue in that place.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let again = stating(kept_by(asked.place(&again)));
    // Under a wait of zero nothing is asked: the host's own engine decides
    // the request under a number of the mint, and its limit has no room.
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let refused = asked.place(&again).map(drop).expect_err("no room");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    let refusal = refused.refusal();
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    assert_eq!(again.refusal_amount(), Some(LimitAmount::Requests));
    drop(first);
    assert!(silent(&mut peer), "a refusal tells its controller nothing");
}
