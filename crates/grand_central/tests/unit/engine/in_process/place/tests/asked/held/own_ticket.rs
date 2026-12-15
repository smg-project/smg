//! On an unanswered first ask that the host's spec holds for retry, the host waits for controller
//! placement regardless of the admission's load limits. The host ticket stays local and receives
//! no turn from the controller.

use super::*;
use crate::document::spec::TenantSpec;

/// Without a retry time, the one-second retry coincides with the admission's maximum wait here.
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
    let sheds = [
        r#"smg_policy_sheds_total{reason="flow-limit",name="admission"} 1"#,
        r#"smg_policy_sheds_total{reason="policy-declined",name="admission-closed"} 1"#,
    ];
    assert_eq!(shed_rows(host.engine), sheds);
}

/// A failed-send retry and `asked_again` on the first attempt both bypass the host ticket.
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

/// Send the original priority so the controller can apply its own tenant limit.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_reads_a_band_cut_to_its_tenants_highest() {
    let mut document = admitting("enforce");
    let highest = TenantSpec {
        max_priority: Some(TOP),
        ..TenantSpec::default()
    };
    document.tenants.insert("*".to_owned(), highest);
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_tenants()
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
    assert_eq!(stated, TOP + 1, "the band that the request asks");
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

/// A host ticket requires all the model's bindings to name the admission.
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

/// `holds_own` requires a host that can hold requests and an enforcing admission that holds them.
#[test]
fn the_word_on_the_hosts_own_ticket_follows_the_document_in_force() {
    let engine = holding(true);
    assert!(engine.holds_own(), "an admission under enforce");
    assert!(!holding(false).holds_own(), "no admission");
    assert!(!holds(admitting("count-only")).holds_own(), "count-only");
    // Validation rejects an enforcing admission if the host cannot hold requests.
    let mut stock = admitting("count-only");
    stock.generation = 1;
    let catalog = StageRegistry::builtin();
    let stock = AppliedSpec::validate_in(&stock, &catalog, &[]);
    let stock = InProcess::new(stock.expect("the document validates"));
    assert!(!stock.holds_own(), "a host that holds no request");
    let mut next = admitting("count-only");
    next.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    assert!(!engine.holds_own(), "behind a document under count-only");
}

/// A replacement queue inherits at most the host ticket's remaining wait.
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

/// A refusal's retry time acts as a turn here. The next ask uses the remaining ticket time even
/// when the host specifies a shorter nonzero wait.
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

#[derive(Clone, Copy, Debug)]
enum OwnEnd {
    GivenUp,
    /// A ticket of its controller takes its place.
    Replaced,
    /// The upkeep drops it behind its longest wait.
    Swept,
    Closed,
}

/// `TICKET` is the oldest of 1,024 released tickets. If a host ticket displaced it, its late turn
/// would occupy one of 1,024 turn slots and the last extra turn would end the session.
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

/// Only controller tickets need space for turns that race with release.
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

/// A request rebuilt with a minted number must borrow the host's refusal cell so the host can read
/// the amount alongside the typed refusal.
#[tokio::test(start_paused = true)]
async fn a_limits_refusal_under_a_number_of_the_mint_names_its_amount_in_the_hosts_cell() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut limited = admitting("enforce");
    let limit = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = limited.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(limit).expect("a limit");
    let host = Host::of(holds(limited), 2, &peer);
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

    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let again = stating(kept_by(asked.place(&again)));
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
