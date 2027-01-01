use std::{cell::Cell, rc::Rc};

use super::*;
use crate::{engine::in_process::document::tests::behind_the_store, service::client::apply_pushes};

fn reading() -> serde_json::Value {
    json!({ "single": [{ "limit": 64, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] })
}

fn limited(load_limits: serde_json::Value) -> PolicySpec {
    let mut document = admitting();
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(load_limits).expect("load limits");
    document
}

fn charging(mut document: PolicySpec) -> PolicySpec {
    let rate = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(rate).expect("a limit");
    document
}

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

fn answers(host: &Host) -> u64 {
    let mut answers = 0;
    host.engine.admission_counts(|count| answers += count.count);
    answers
}

fn charged(host: &Host) -> bool {
    let arrival = host.engine.place(&host.request()).map(drop);
    let refusal = arrival.err().and_then(|refused| refused.refusal());
    matches!(refusal, Some(Refusal::Limit { .. }))
}

async fn unasked<'a>(host: &Host, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, request, Duration::ZERO);
    ask.await.place(request)
}

#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = charging(limited(reading()));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

#[tokio::test(start_paused = true)]
async fn a_ticket_no_later_ask_mends_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = charging(limited(reading()));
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

#[tokio::test(start_paused = true)]
async fn a_first_ask_of_bindings_in_part_is_placed_under_a_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let document = in_part(charging(limited(reading())));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

async fn placed_under_a_signal(by_signal: serde_json::Value) {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut document = charging(limited(by_signal));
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

#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_that_names_a_signal() {
    let in_sum = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] }] });
    placed_under_a_signal(in_sum).await;
}

#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_a_load_limit_whose_capacity_is_a_signal() {
    let as_capacity =
        json!({ "single": [{ "limit": "signal.held", "metrics": [{ "name": "sent.requests" }] }] });
    placed_under_a_signal(as_capacity).await;
}

#[tokio::test(start_paused = true)]
async fn a_first_ask_of_bindings_in_part_is_judged_by_a_load_limit_of_sends() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let sends = json!({ "single": [
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 3, "metrics": [{ "name": "load.queued" }] }
    ] });
    let host = Host::of(holds(in_part(limited(sends))), 2, &peer);
    let request = host.request();
    let first = host.engine.place(&request).expect("room");
    let second = unasked(&host, &request).await.expect("the last room");
    assert!(!Arc::ptr_eq(&first.worker, &second.worker));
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

#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_is_placed_under_one_load_limit_of_each_kind() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let of_each = json!({
        "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }, { "limit": 64, "metrics": [{ "name": "load.queued" }] }],
    });
    let document = charging(limited(of_each));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 1, "the limit on sends counts a pass");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

#[tokio::test(start_paused = true)]
async fn an_ask_with_no_answer_at_its_turn_leaves_the_engines_own_ticket_to_the_engine() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let sends = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let host = Host::of(holds(in_part(limited(sends))), 2, &peer);
    let request = host.request();
    let first = host.engine.place(&request).expect("room");
    let second = host.engine.place(&request).expect("the last room");
    let waits = unanswered(&host, &mut peer, &request).await.map(drop);
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("the engine's load limit is full: {waits:?}");
    };

    drop(first);
    host.engine.upkeep(Instant::now());
    assert_eq!(host.engine.turn(engines).await, Turn::Now);

    // Apply this limit after the turn. Under a controller it could never grant the turn itself.
    let by_report = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut next = in_part(limited(by_report));
    next.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");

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

const LOAD_LIMIT_SERIES: [&str; 2] = [
    "smg_policy_admission_load_limit_use_ratio{",
    "smg_policy_admission_load_limit_workers{",
];

const NO_ROW: [&str; 0] = [];

fn load_limit_rows(host: &Host) -> Vec<String> {
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let told = |row: &&str| {
        LOAD_LIMIT_SERIES
            .iter()
            .any(|series| row.starts_with(series))
    };
    page.lines().filter(told).map(str::to_owned).collect()
}

fn placed_and_said<'a>(
    host: &Host,
    request: &PlaceRequest<'a>,
) -> (Result<Placement<'a>, Unplaced>, String) {
    let mut placed = None;
    let said = logged(|| {
        placed = Some(host.engine.place(request));
        host.engine.upkeep(Instant::now());
    });
    (placed.expect("the call ran"), said)
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_that_reads_a_report_is_shown_and_said_nowhere_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let request = host.request();
    let wait = Duration::ZERO;
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, &request, wait);
    let asked = ask.await;
    let mut placed = None;
    let said = logged(|| {
        placed = Some(asked.place(&request));
        host.engine.upkeep(Instant::now());
    });
    let placement = placed.expect("the call ran");
    let placement = placement.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert!(!said.contains("counts no worker"), "no warning: {said}");
    assert_eq!(load_limit_rows(&host), NO_ROW, "no row of a load limit");
    drop(placement);
}

#[tokio::test(start_paused = true)]
async fn the_engines_own_call_is_held_by_no_load_limit_that_reads_a_report_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let request = host.request();
    let first = unasked(&host, &request).await;
    let first = first.expect("the host's own engine places it");
    let (own, said) = placed_and_said(&host, &request);
    let own = own.expect("no ticket by a load limit that reads a report");
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(!said.contains("counts no worker"), "no warning: {said}");
    assert_eq!(load_limit_rows(&host), NO_ROW, "no row of a load limit");
    drop((first, own));
}

#[tokio::test(start_paused = true)]
async fn a_host_whose_controllers_specs_are_read_is_under_a_controller_from_there() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let catalog = StageRegistry::builtin().holding_requests();
    let put = |_: PolicySpec, spec: AppliedSpec| host.engine.apply(spec);
    let mut reads = pin!(apply_pushes(&host.link, host.engine, &catalog, &[], put));
    tokio::select! {
        biased;
        () = &mut reads => panic!("the pass ends with its future alone"),
        () = tokio::task::yield_now() => {}
    }
    let request = host.request();
    let (own, said) = placed_and_said(&host, &request);
    let own = own.expect("no ticket by a load limit that reads a report");
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(!said.contains("counts no worker"), "no warning: {said}");
    assert_eq!(load_limit_rows(&host), NO_ROW, "no row of a load limit");
    drop(own);
}

#[tokio::test(start_paused = true)]
async fn a_spec_put_in_force_under_a_controller_tells_no_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let request = host.request();
    let first = unasked(&host, &request).await;
    drop(first.expect("the host's own engine places it"));

    let by_report = json!({ "single": [{ "limit": 32, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut next = limited(by_report);
    next.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");

    let (own, said) = placed_and_said(&host, &request);
    let own = own.expect("no ticket by a load limit that reads a report");
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(!said.contains("counts no worker"), "no warning: {said}");
    assert_eq!(load_limit_rows(&host), NO_ROW, "no row of a load limit");
    drop(own);
}

#[tokio::test(start_paused = true)]
async fn a_host_that_asks_no_controller_keeps_a_load_limit_that_counts_no_worker() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let request = host.request();
    let (own, said) = placed_and_said(&host, &request);
    let own = own.expect("missing reports do not block a ready worker");
    assert_eq!(answers(&host), 1, "the admission judged the request");
    assert_eq!(
        said.matches("counts no worker: it measures no capacity")
            .count(),
        1,
        "{said}"
    );
    let rows = load_limit_rows(&host);
    let labels = format!(r#"admission="batch",model="{MODEL}",role="single",load_limit="0"}}"#);
    let [ratio, workers] = LOAD_LIMIT_SERIES;
    let shown = [format!("{ratio}{labels} 1"), format!("{workers}{labels} 0")];
    assert_eq!(rows, shown, "the load limit as it stands");
    drop(own);
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_of_sends_keeps_its_rows_and_its_judgment_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let sends = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let host = Host::of(holds(limited(sends)), 2, &peer);
    let request = host.request();
    let first = unasked(&host, &request).await;
    let first = first.expect("room");
    let second = host.engine.place(&request).expect("the last room");
    let (third, said) = placed_and_said(&host, &request);
    let third = third.map(drop);
    let Err(Unplaced::Held(ticket)) = third else {
        panic!("the engine's load limit is full: {third:?}");
    };
    assert!(!said.contains("counts no worker"), "it counts two: {said}");
    let rows = load_limit_rows(&host);
    let labels = format!(r#"admission="batch",model="{MODEL}",role="single",load_limit="0"}}"#);
    let [ratio, workers] = LOAD_LIMIT_SERIES;
    let shown = [format!("{ratio}{labels} 1"), format!("{workers}{labels} 2")];
    assert_eq!(rows, shown, "the load limit as it stands");
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    drop((first, second));
}

/// Mark the spec as under a controller before publishing it. A thread with no cached spec can read
/// it before `apply` returns.
#[tokio::test(start_paused = true)]
async fn a_request_placed_behind_the_store_of_a_spec_takes_no_ticket_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited(reading())), 2, &peer);
    let host: &'static Host = Box::leak(Box::new(host));
    let request = host.request();
    let first = unasked(host, &request).await;
    drop(first.expect("the host's own engine places it"));

    let by_report = json!({ "single": [{ "limit": 32, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut next = limited(by_report);
    next.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);

    let answered = Rc::new(Cell::new(None));
    let answer = Rc::clone(&answered);
    behind_the_store(move || {
        let (engine, list) = (host.engine, &host.list);
        let placed = thread::scope(|scope| {
            let place = scope.spawn(move || {
                let lists = WorkerLists::Single(list.lent());
                let request = PlaceRequest {
                    request_id: Some(ID),
                    ..PlaceRequest::of(MODEL, lists)
                };
                engine.place(&request).map(drop)
            });
            place.join().expect("the thread's call")
        });
        answer.set(Some(placed));
    });
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    let placed = answered.take().expect("the step ran behind the store");
    placed.expect("no ticket by a load limit that reads a report");
    assert_eq!(answers(host), 0, "no answer is counted");
}

#[tokio::test(start_paused = true)]
async fn place_saying_without_fallback_releases_filed_ticket_and_leaves_given_up_none() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut document = admitting();
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": HINT, "max": HINT },
            "queues": [{ "priority": TOP, "size": 1, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    let host = Host::of(holds(document), 1, &peer);

    let first = host.engine.place(&host.request()).expect("first slot");
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    assert!(host.engine.asked_waiter(ticket.id).is_some());

    drop(first);
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);

    let retry = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, &retry, Duration::ZERO);
    let asked = ask.await;
    assert!(asked.by_host().is_some());
    let (res, gave_up) = asked.place_saying_without_fallback(&retry);
    assert!(matches!(res, Err(Unplaced::Shed { .. })), "got {res:?}");
    assert_eq!(gave_up, None);
    assert!(host.engine.asked_waiter(ticket.id).is_none());
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn hold_without_fallback_files_kept_ask_without_local_placement() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut document = admitting();
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.scheduler.as_mut().expect("scheduler").queues[0].timeout_ms = Some(3_000);
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();

    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = peer.requests.next().await.expect("initial ask");
    assert_eq!(sent.ticket, None);
    let asked = timeout(PATIENCE, ask).await.expect("wait ends");
    assert!(asked.has_kept());
    let Some(Unplaced::Held(own)) = asked.hold_without_fallback(&request) else {
        panic!("expected Held ticket from hold_without_fallback");
    };
    assert_ne!(own.id & LeaseId::OWN, 0);
    assert!(host.engine.asked_waiter(own.id).is_some());
    assert!(silent(&mut peer));

    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again))
        .await
        .expect("kept answer resolves");
    assert!(!asked.has_kept());
    let (placed, gave_up) = asked.place_saying_without_fallback(&again);
    assert_eq!(gave_up, None);
    let placement = placed.expect("controller pick placed");
    assert_eq!(placement.profile, "controller");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn no_fallback_unanswered_releases_engine_issued_ticket_on_one_slot_queue() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let mut document = in_part(admitting());
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": HINT, "max": HINT },
            "queues": [{ "priority": TOP, "size": 1, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    let host = Host::of(holds(document), 1, &peer);

    // Hold an engine-issued ticket (`LeaseId::OWN`, not on the asked file), turn it, and fail
    // the re-ask through `place_saying_without_fallback`.
    let first = host.engine.place(&host.request()).expect("first slot");
    let waits = unanswered(&host, &mut peer, &host.request())
        .await
        .map(drop);
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("expected engine-issued Held ticket: {waits:?}");
    };
    assert_ne!(engines.id & LeaseId::OWN, 0);
    assert!(host.engine.asked_waiter(engines.id).is_none());

    drop(first);
    host.engine.upkeep(Instant::now());
    assert_eq!(host.engine.turn(engines).await, Turn::Now);

    let retry = PlaceRequest {
        ticket: Some(engines),
        ..host.request()
    };
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &retry, Duration::ZERO)
        .await;
    assert!(asked.by_host().is_some());
    let (res, gave_up) = asked.place_saying_without_fallback(&retry);
    assert!(matches!(res, Err(Unplaced::Shed { .. })), "got {res:?}");
    assert_eq!(gave_up, None);

    // The engine-issued reservation must be gone and counted as `end="client"`, not `end="turn"`.
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let waiting = r#"smg_policy_admission_held{admission="batch"} 0"#;
    assert!(page.lines().any(|row| row == waiting), "leaked: {page}");
    let client_one =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="client"} 1"#;
    let turn_zero =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="turn"} 0"#;
    assert!(
        page.lines().any(|row| row == client_one),
        "expected end=client after unanswered place_saying_without_fallback: {page}"
    );
    assert!(
        page.lines().any(|row| row == turn_zero),
        "unanswered exit must not count end=turn: {page}"
    );
    let next = host
        .engine
        .place(&host.request())
        .expect("single slot is immediately free after release");

    // Same release path when `hold_without_fallback` cannot keep an engine-issued ticket.
    let waits2 = unanswered(&host, &mut peer, &host.request())
        .await
        .map(drop);
    let Err(Unplaced::Held(engines2)) = waits2 else {
        panic!("expected second engine-issued Held ticket: {waits2:?}");
    };
    drop(next);
    host.engine.upkeep(Instant::now());
    assert_eq!(host.engine.turn(engines2).await, Turn::Now);

    let retry2 = PlaceRequest {
        ticket: Some(engines2),
        ..host.request()
    };
    let asked2 = host
        .engine
        .place_asked(&host.link, &host.objects, &retry2, Duration::ZERO)
        .await;
    assert!(asked2.hold_without_fallback(&retry2).is_none());
    let mut page2 = String::new();
    host.engine.render_series(&mut page2);
    assert!(page2.lines().any(|row| row == waiting), "leaked2: {page2}");
    let client_two =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="client"} 2"#;
    assert!(
        page2.lines().any(|row| row == client_two),
        "expected end=client=2 after unanswered hold_without_fallback: {page2}"
    );
    assert!(
        page2.lines().any(|row| row == turn_zero),
        "unanswered hold_without_fallback must not count end=turn: {page2}"
    );
    let final_slot = host
        .engine
        .place(&host.request())
        .expect("single slot is immediately free after hold_without_fallback");
    drop(final_slot);
}

#[tokio::test(start_paused = true)]
async fn no_fallback_unanswered_host_own_ticket_counts_client_end_only() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();

    // Host-minted `own_ticket` sits on the asked file (`OWN | UNANSWERED`); unanswered
    // no-fallback retries must release it via `given_up` (`end="client"`), not `end="turn"`.
    let own1 = own_ticket(&host, &mut peer, &request).await;
    assert_ne!(own1.id & LeaseId::OWN, 0);
    assert!(host.engine.asked_waiter(own1.id).is_some());
    let retry1 = PlaceRequest {
        ticket: Some(own1),
        ..host.request()
    };
    let asked1 = host
        .engine
        .place_asked(&host.link, &host.objects, &retry1, Duration::ZERO)
        .await;
    assert!(asked1.by_host().is_some());
    let (res1, gave_up1) = asked1.place_saying_without_fallback(&retry1);
    assert!(matches!(res1, Err(Unplaced::Shed { .. })), "got {res1:?}");
    assert_eq!(gave_up1, None);

    let mut page1 = String::new();
    host.engine.render_series(&mut page1);
    let waiting = r#"smg_policy_admission_held{admission="batch"} 0"#;
    let client_one =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="client"} 1"#;
    let turn_zero =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="turn"} 0"#;
    assert!(page1.lines().any(|row| row == waiting), "leaked1: {page1}");
    assert!(
        page1.lines().any(|row| row == client_one),
        "expected end=client=1 for host own_ticket: {page1}"
    );
    assert!(
        page1.lines().any(|row| row == turn_zero),
        "unanswered place_saying_without_fallback must not count end=turn: {page1}"
    );

    let own2 = own_ticket(&host, &mut peer, &request).await;
    assert_ne!(own2.id & LeaseId::OWN, 0);
    assert!(host.engine.asked_waiter(own2.id).is_some());
    let retry2 = PlaceRequest {
        ticket: Some(own2),
        ..host.request()
    };
    let asked2 = host
        .engine
        .place_asked(&host.link, &host.objects, &retry2, Duration::ZERO)
        .await;
    assert!(asked2.hold_without_fallback(&retry2).is_none());

    let mut page2 = String::new();
    host.engine.render_series(&mut page2);
    let client_two =
        r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="client"} 2"#;
    assert!(page2.lines().any(|row| row == waiting), "leaked2: {page2}");
    assert!(
        page2.lines().any(|row| row == client_two),
        "expected end=client=2 for host own_ticket: {page2}"
    );
    assert!(
        page2.lines().any(|row| row == turn_zero),
        "unanswered hold_without_fallback must not count end=turn: {page2}"
    );
}
