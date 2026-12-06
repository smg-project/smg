//! A request that the asked call hands to its host's own engine with no
//! answer of its controller. No controller judged it, so the engine
//! charges and judges it. It holds that request under no load limit that
//! reads a report: under a controller the host hears none. Under load
//! limits that count sends alone it judges the request by its own count.

use super::*;

/// The load limits of one that reads a load report beside its sends.
fn reading() -> serde_json::Value {
    json!([{ "used": { "load.queued": 1, "sent.requests": 1 }, "capacity": 64 }])
}

/// The document of [`admitting`] under `mode`, whose admission states
/// `load_limits` in the place of its own. A spec whose load limit reads a
/// report states a report's oldest age, so this one does.
fn limited(mode: &str, load_limits: serde_json::Value) -> PolicySpec {
    let mut document = admitting(mode);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(load_limits).expect("load limits");
    document.view.max_report_age_ms = Some(15_000);
    document
}

/// `document` with one request a minute as its admission's rate limit,
/// enforced: the request that takes it shows the next arrival refused.
fn charging(mut document: PolicySpec) -> PolicySpec {
    let rate = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(rate).expect("a limit");
    document
}

/// `document` with a second binding of its model ahead of the first, for
/// the bands above the admission's, which names none: the model's
/// bindings then name the admission in part.
fn in_part(mut document: PolicySpec) -> PolicySpec {
    let mut above = document.bindings[0].clone();
    above.admission = None;
    above.matcher.priority = Some(Bounds {
        min: Some(TOP + 1),
        max: None,
    });
    document.bindings.insert(0, above);
    document
}

/// The answers the host's own engine counted for its admission, of every
/// band and result together.
fn answers(host: &Host) -> u64 {
    let mut answers = 0;
    host.engine.admission_counts(|count| answers += count.count);
    answers
}

/// Whether the host's own rate limit has no room for an arrival: the one
/// request a minute of [`charging`] was taken.
fn charged(host: &Host) -> bool {
    let arrival = host.engine.place(&host.request()).map(drop);
    let refusal = arrival.err().and_then(|refused| refused.refusal());
    matches!(refusal, Some(Refusal::Limit { .. }))
}

/// What the host's own engine answers `request` under a wait of zero:
/// nothing is asked, and no later ask mends it.
async fn unasked<'a>(host: &Host, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, request, Duration::ZERO);
    ask.await.place(request)
}

/// A first ask that no later ask would mend is the host's own engine's to
/// decide. The host's own load limit reads a report and counts no worker,
/// and the engine holds the request on no ticket by it. It counts no
/// answer of the request. The host's own rate limit charges it, once: no
/// controller did.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = charging(limited("enforce", reading()));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// So is a request that states a ticket of its controller's, where no
/// later ask would mend its ask: the ticket is given up by name, and the
/// host's own engine places the request under a load limit that reads a
/// report. Its rate limit charges the request as an arrival.
#[tokio::test(start_paused = true)]
async fn a_ticket_no_later_ask_mends_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = charging(limited("enforce", reading()));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let queue = held(&host, &mut peer, &request, queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(queue),
        ..host.request()
    };
    let placed = unasked(&host, &again).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// A first ask with no answer, of a model whose bindings name the
/// admission in part, is the host's own engine's to decide: the host keeps
/// it on no ticket of its own. Under a load limit that reads a report the
/// engine places it, with no ticket and no count, and its rate limit
/// charges it once.
#[tokio::test(start_paused = true)]
async fn a_first_ask_of_bindings_in_part_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = in_part(charging(limited("enforce", reading())));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// What the two cases of a signal ask under `by_signal`, the load limits
/// of one that names the declared signal `held`: a first ask that no
/// later ask would mend is placed, counts no answer, and is charged once
/// by the host's own rate limit.
async fn placed_under_a_signal(by_signal: serde_json::Value) {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut document = charging(limited("enforce", by_signal));
    let signal = json!({ "unit": "tokens", "max_age_ms": 60_000 });
    let signal = serde_json::from_value(signal).expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// A load limit that names a signal in its sum reads a report as one
/// that names a field of it does: a host under a controller hears no
/// value of the signal, and the engine holds a request with no answer
/// under no such load limit.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_that_names_a_signal() {
    let in_sum = json!([{ "used": { "sent.requests": 1, "signal.held": 1 }, "capacity": 100 }]);
    placed_under_a_signal(in_sum).await;
}

/// So does a load limit whose capacity is a signal, under a sum of sends
/// alone: its ceiling is its workers' values, and the host hears none.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_whose_capacity_is_a_signal() {
    let as_capacity = json!([{ "used": { "sent.requests": 1 }, "capacity": "signal.held" }]);
    placed_under_a_signal(as_capacity).await;
}

/// Under `count-only` the engine counts no `would-hold` for a request with
/// no answer, by a load limit that reads a report and counts no worker:
/// the request is placed, and no answer of it is counted.
#[tokio::test(start_paused = true)]
async fn a_first_ask_with_no_answer_counts_no_would_hold_by_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited("count-only", reading())), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no `would-hold`");
    drop(placement);
}

/// Under load limits that count sends alone the host's own engine judges
/// a request with no answer by its own count, as it did: a first ask of a
/// model whose bindings name the admission in part waits on a ticket of
/// the engine's own where two arrivals filled the load limit, and counts
/// as `held`.
#[tokio::test(start_paused = true)]
async fn a_first_ask_of_bindings_in_part_is_judged_by_a_load_limit_of_sends() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let sends = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
    let host = Host::of(holds(in_part(limited("enforce", sends))), 2, &peer);
    let request = host.request();
    let first = host.engine.place(&request).expect("room");
    let second = host.engine.place(&request).expect("the last room");
    let waits = unanswered(&host, &mut peer, &request).await.map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the engine's load limit is full: {waits:?}");
    };
    assert_ne!(ticket.id & LeaseId::OWN, 0, "a number of the host's own");
    let filed = host.engine.asked_waiter(ticket.id);
    assert!(filed.is_none(), "on the engine's own file, not the host's");
    assert_eq!(answers(&host), 3, "two passes, and the request `held`");
    drop((first, second));
}

/// An admission with one load limit of each kind is passed whole. Every
/// load limit of an admission judges every request of it, so the one that
/// reads a report alone held such a request whatever the one of sends
/// read: under a controller it counts no worker. The engine now places
/// the request, with no ticket and no count.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_one_load_limit_of_each_kind() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let of_each = json!([
        { "used": { "sent.requests": 1 }, "capacity": 64 },
        { "used": { "load.queued": 1 }, "capacity": 64 }
    ]);
    let document = charging(limited("enforce", of_each));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// A ticket of the engine's own file is the engine's to take at its turn,
/// where the ask at that turn gets no answer too. The request states the
/// ticket to the engine and no word of an ask with no answer, so the
/// engine takes it at the turn under a load limit that reads a report as
/// under any other: the ticket ends as a `turn`, and none waits. Such a
/// load limit comes here with a spec put in force behind the turn: under
/// a controller no turn comes by one.
#[tokio::test(start_paused = true)]
async fn an_ask_with_no_answer_at_its_turn_leaves_the_engines_own_ticket_to_the_engine() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let sends = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
    let host = Host::of(holds(in_part(limited("enforce", sends))), 2, &peer);
    let request = host.request();
    let first = host.engine.place(&request).expect("room");
    let second = host.engine.place(&request).expect("the last room");
    let waits = unanswered(&host, &mut peer, &request).await.map(drop);
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("the engine's load limit is full: {waits:?}");
    };

    // A room comes free, and the ticket's turn with it.
    drop(first);
    host.engine.upkeep(Instant::now());
    assert_eq!(host.engine.turn(engines).await, Turn::Now);

    // A spec whose load limit reads a report beside its sends is put in
    // force behind that turn.
    let by_report = json!([{ "used": { "load.queued": 1, "sent.requests": 1 }, "capacity": 1 }]);
    let mut next = in_part(limited("enforce", by_report));
    next.generation = 2;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");

    // The request comes back at that turn, and no later ask mends its ask.
    let again = PlaceRequest {
        ticket: Some(engines),
        ..host.request()
    };
    let taken = unasked(&host, &again).await;
    let taken = taken.expect("the engine takes the request at its turn");
    assert!(host.decided_itself(&taken));
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let turn = r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="turn"} 1"#;
    assert!(page.lines().any(|row| row == turn), "a turn: {page}");
    let waiting = r#"smg_policy_admission_held{admission="batch"} 0"#;
    assert!(page.lines().any(|row| row == waiting), "none waits: {page}");
    drop((second, taken));
}
