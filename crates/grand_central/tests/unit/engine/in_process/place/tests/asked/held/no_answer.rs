//! On local fallback the engine judges and charges an unanswered arrival once unless an engine
//! ticket already booked its turn.
//! Under a controller the host receives no load reports. For asked and direct placement, limits
//! requiring reports count no workers, hold no requests and emit neither load-limit rows nor the
//! zero-worker warning. Independent send limits still count local sends.

use std::{cell::Cell, rc::Rc};

use super::*;
use crate::{
    engine::{in_process::document::tests::behind_the_store, AdmissionResult},
    service::client::apply_pushes,
};

fn reading() -> serde_json::Value {
    json!({ "single": [{ "limit": 64, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] })
}

/// A limit that reads reports requires a maximum report age.
fn limited(mode: &str, load_limits: serde_json::Value) -> PolicySpec {
    let mut document = admitting(mode);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(load_limits).expect("load limits");
    document.view.max_report_age_ms = Some(15_000);
    document
}

fn charging(mut document: PolicySpec) -> PolicySpec {
    let rate = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(rate).expect("a limit");
    document
}

/// Only some bindings name the admission, so the host cannot mint its own ticket.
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

/// Across all priorities and results.
fn answers(host: &Host) -> u64 {
    let mut answers = 0;
    host.engine.admission_counts(|count| answers += count.count);
    answers
}

/// A limit refusal on the next arrival shows that the request used [`charging`]'s quota.
fn charged(host: &Host) -> bool {
    let arrival = host.engine.place(&host.request()).map(drop);
    let refusal = arrival.err().and_then(|refused| refused.refusal());
    matches!(refusal, Some(Refusal::Limit { .. }))
}

/// Zero wait sends no ask and rules out waiting for another attempt here.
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

/// The host charges the request as an arrival when it gives up the controller's ticket here.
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

/// `by_signal` names `held`. A signal in the sum requires a report, as does a ceiling based on
/// workers' signal values even when the sum counts only sends.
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

#[tokio::test(start_paused = true)]
async fn a_first_ask_of_bindings_in_part_is_judged_by_a_load_limit_of_sends() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let sends = json!({ "single": [
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 3, "metrics": [{ "name": "load.queued" }] }
    ] });
    let host = Host::of(holds(in_part(limited("enforce", sends))), 2, &peer);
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
    let document = charging(limited("enforce", of_each));
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unasked(&host, &request).await;
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(answers(&host), 1, "the limit on sends counts a pass");
    assert!(charged(&host), "the host's own limit charged it");
    drop(placement);
}

/// The engine sees its ticket at its turn without any indication that the ask went unanswered.
#[tokio::test(start_paused = true)]
async fn an_ask_with_no_answer_at_its_turn_leaves_the_engines_own_ticket_to_the_engine() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let sends = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let host = Host::of(holds(in_part(limited("enforce", sends))), 2, &peer);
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
    let mut next = in_part(limited("enforce", by_report));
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

/// These series are common to load limits. A third counts workers without a running window.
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

fn would_hold(host: &Host) -> u64 {
    let mut counted = 0;
    host.engine.admission_counts(|count| {
        if count.result == AdmissionResult::WouldHold {
            counted += count.count;
        }
    });
    counted
}

/// Capture both placement and upkeep for a route that asks no controller.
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
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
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
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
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
async fn the_engines_own_call_counts_no_would_hold_by_such_a_load_limit_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited("count-only", reading())), 2, &peer);
    let request = host.request();
    let first = unasked(&host, &request).await;
    let first = first.expect("the host's own engine places it");
    let (own, said) = placed_and_said(&host, &request);
    let own = own.expect("`count-only` holds nobody");
    assert_eq!(would_hold(&host), 0, "no `would-hold` is counted");
    assert_eq!(answers(&host), 0, "no answer is counted");
    assert!(!said.contains("counts no worker"), "no warning: {said}");
    assert_eq!(load_limit_rows(&host), NO_ROW, "no row of a load limit");
    drop((first, own));
}

/// The first poll of the spec reader suffices, even before a push or an unanswered ask.
#[tokio::test(start_paused = true)]
async fn a_host_whose_controllers_specs_are_read_is_under_a_controller_from_there() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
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

/// The engine tracks whether it is under a controller across spec changes.
#[tokio::test(start_paused = true)]
async fn a_spec_put_in_force_under_a_controller_tells_no_load_limit_that_reads_a_report() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
    let request = host.request();
    let first = unasked(&host, &request).await;
    drop(first.expect("the host's own engine places it"));

    let by_report = json!({ "single": [{ "limit": 32, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut next = limited("enforce", by_report);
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

/// Without a controller, a report-based limit still applies while it has no reports.
#[tokio::test(start_paused = true)]
async fn a_host_that_asks_no_controller_keeps_a_load_limit_that_counts_no_worker() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
    let request = host.request();
    let (own, said) = placed_and_said(&host, &request);
    let own = own.map(drop);
    let Err(Unplaced::Held(ticket)) = own else {
        panic!("the load limit counts no worker: {own:?}");
    };
    assert_eq!(said.matches("counts no worker").count(), 1, "{said}");
    let rows = load_limit_rows(&host);
    let labels = format!(r#"admission="batch",model="{MODEL}",role="single",load_limit="0"}}"#);
    let [ratio, workers] = LOAD_LIMIT_SERIES;
    let shown = [format!("{ratio}{labels} 1"), format!("{workers}{labels} 0")];
    assert_eq!(rows, shown, "the load limit as it stands");
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_of_sends_keeps_its_rows_and_its_judgment_under_a_controller() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let sends = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let host = Host::of(holds(limited("enforce", sends)), 2, &peer);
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
    let host = Host::of(holds(limited("enforce", reading())), 2, &peer);
    // The step borrows nothing of the case: the host is never freed.
    let host: &'static Host = Box::leak(Box::new(host));
    let request = host.request();
    let first = unasked(host, &request).await;
    drop(first.expect("the host's own engine places it"));

    let by_report = json!({ "single": [{ "limit": 32, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut next = limited("enforce", by_report);
    next.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);

    let answered = Rc::new(Cell::new(None));
    let answer = Rc::clone(&answered);
    behind_the_store(move || {
        let (engine, list) = (host.engine, &host.list);
        let placed = thread::scope(|scope| {
            // A request crosses no thread: the thread states its own.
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
