//! For requests covered by the plan, `enforce` checks pair capacity on the first ask,
//! with or without items. See the empty encoder pool cases for the exception. A held
//! request gets a ticket before any decision, lease or encoder choice. The pair's lease
//! keeps a prefill booking until the host sends to the prefill or releases the placement.

use std::{
    pin::pin,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{admitted::by_turns, encoders_load_limit::queued, *};
use crate::{
    document::spec::Admission,
    engine::{
        decision::BINDING,
        framework::admission::{booked::tests::booked, AdmissionResult},
        in_process::task::tests::{monitor, publish_reports, settle},
        Turn,
    },
    tracking::lease::Side,
};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// The host supplies priority and can hold up to eight tickets for priorities below zero.
fn holding(mut document: PolicySpec, lines: Value) -> &'static InProcess {
    let written = json!({
        "load_limits": lines,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

fn held(engine: &InProcess) -> (Vec<f64>, usize) {
    let mut used = Vec::new();
    engine.admission_load_limits(|line| used.push(line.used));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (used, booked(admitted.expect("an admission is on")))
}

fn counted(engine: &InProcess, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.result == result {
            count = row.count;
        }
    });
    count
}

fn request<'a>(
    three: &'a Three,
    said: Said<'a>,
    encode: Option<EncodeItems<'static>>,
    ticket: Option<Ticket>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        encode,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists(said)))
    }
}

#[test]
fn an_encode_request_books_its_part_as_its_pair_does() {
    let lines = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = holding(by_turns(), lines);
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 2]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let mut first = place(Some(item)).expect("room on both pools");
    assert_eq!(first.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    first.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 0),
        "the prefill is a send: the load limit reads the same"
    );
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the decode is read once");

    let second = place(Some(item)).expect("room on both pools");
    assert_eq!(held(engine), (vec![2.0, 2.0], 1));

    // Round-robin leaves one send free on each prefill.
    let fitted: Vec<_> = (0..2).map(|_| place(Some(item)).expect("room")).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    let waits = place(Some(item)).map(drop);
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "each prefill is at its limit: {waits:?}"
    );
    let bare = place(None).map(drop);
    assert!(
        matches!(bare, Err(Unplaced::Held(_))),
        "with no item, by the pair's road: {bare:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 3),
        "a held request books none"
    );

    drop(second);
    assert_eq!(held(engine), (vec![3.0, 4.0], 2), "given up whole");
    drop((first, fitted));
}

#[tokio::test]
async fn a_held_encode_request_is_placed_at_its_tickets_turn() {
    let lines = json!({ "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(by_turns(), lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |ticket| engine.place(&request(&three, said, Some(item), ticket));

    let first = place(None).expect("room");
    assert_eq!(held(engine), (vec![1.0], 1));
    let waits = place(None).map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![1.0], 1), "a held request books none");

    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [0.0], "a turn puts nothing on a worker");
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(placed.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "a turn is the ticket's: it is not counted again"
    );
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![0.0], 0));
}

/// Giving up the first decision because of the lighter encoder's open breaker ends its
/// booking. The later ask books nothing, so the prefill limit counts only the send here.
#[test]
fn a_request_given_up_at_an_encoder_books_no_part_at_its_later_ask() {
    let lines = json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(keeping(), lines);
    let three = Three::of([1, 1, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        priority: -100,
        ..asking(three.lists((&[PLAIN; 2], &[1])), item)
    };
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1]), "decided again");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "asked once a call"
    );
    assert_eq!(
        held(engine),
        (vec![0.0], 0),
        "the pick given up ended its booking, and the later ask books none"
    );
    placement.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "from its send the load limit reads it"
    );
}

/// Encoder work is still on its way to the prefill. A sweep cannot expire that booking.
#[test]
fn a_booking_stands_until_its_send_or_until_its_host_lets_the_request_go() {
    let lines = json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(by_turns(), lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let placement = engine
        .place(&request(&three, said, Some(item), None))
        .expect("room");
    assert_eq!(held(engine), (vec![1.0], 1));
    engine.sweep(Instant::now() + Duration::from_secs(3600));
    assert_eq!(held(engine), (vec![1.0], 1), "no clock ends a booking");
    drop(placement);
    assert_eq!(held(engine), (vec![0.0], 0), "its host let the request go");
}

/// The prefill send limit stays out of reach so the encoder queue limit can be tested alone.
fn gated_by_encoders() -> &'static InProcess {
    let lines = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    holding(document, lines)
}

/// Without encoders, a request with an item can pass admission but fail placement,
/// leaving no booking. Without items only the pair's limits apply.
#[test]
fn a_model_with_no_encoder_holds_no_request_by_its_encoders_line() {
    let engine = gated_by_encoders();
    let three = Three::of([1, 1, 0], |_, _| false);
    let said: Said<'_> = (&[], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let bare = place(None).expect("judged by its pair's load limits alone");
    assert_eq!(held(engine).1, 1, "its part is booked");
    let shed = place(Some(item)).map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item: {shed:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket by it");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "both passed the hold"
    );
    assert_eq!(held(engine).1, 1, "a request placed nowhere books no part");
    let mut page = String::new();
    engine.render_series(&mut page);
    let labels = format!(r#"{{admission="batch",model="{MODEL}",role="encode",load_limit="0"}}"#);
    for row in [
        format!("smg_policy_admission_load_limit_use_ratio{labels} 0"),
        format!("smg_policy_admission_load_limit_workers{labels} 0"),
    ] {
        assert!(page.lines().any(|line| line == row), "{row}: {page}");
    }
    drop(bare);
}

/// An empty encoder pool lets a first ask with an item bypass a full prefill limit without
/// booking. A ticket for a request without items must still wait for prefill room.
#[tokio::test(start_paused = true)]
async fn an_empty_pool_of_the_encoders_gives_no_ticket_its_turn() {
    let lines = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    let engine = holding(document, lines);
    let three = Three::of([1, 1, 0], |_, _| false);
    let said: Said<'_> = (&[], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode, ticket| engine.place(&request(&three, said, encode, ticket));

    let first = place(None, None).expect("room on the prefills' load limit");
    let waits = place(None, None).map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit is full: {waits:?}");
    };
    let shed = place(Some(item), None).map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item, and no wait: {shed:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 1, "one ticket");
    assert_eq!(held(engine).1, 1, "the first request's part alone");

    // Keep the same wait across both sweeps and the timeout. Dropping it gives up the ticket.
    let mut turn = pin!(engine.turn(ticket));
    engine.sweep(Instant::now());
    engine.sweep(Instant::now());
    let early = tokio::time::timeout(Duration::from_millis(100), turn.as_mut()).await;
    assert!(early.is_err(), "the ticket waits for its pair's load limit");

    drop(first);
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(held(engine).0[0], 0.0, "a turn puts nothing on a worker");
    let placed = place(None, Some(ticket)).expect("its turn came");
    assert_eq!(held(engine).0[0], 1.0, "its part stands on the prefill");
    drop(placed);
}

#[tokio::test(start_paused = true)]
async fn a_ticket_with_an_item_whose_encoders_left_waits_for_its_pairs_line() {
    // The prefill limit combines local sends and reported queue depth. One waiting fills it.
    let lines = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    let engine = holding(document, lines);
    let mut three = Three::of([1, 1, 1], |_, _| false);
    let reports = |waiting| {
        let mut stated = queued(&[1]);
        let prefill = queued(&[waiting]).into_values().next();
        stated.insert(
            "http://prefill-0:8000".to_owned(),
            prefill.expect("one report"),
        );
        stated
    };
    let (feed, channel) = monitor(&reports(1));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };

    let stands: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let waits = engine
        .place(&request(&three, stands, Some(item), None))
        .map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit is at its ceiling: {waits:?}");
    };
    let mut turn = pin!(engine.turn(ticket));

    three.published[2] =
        PublishedList::with_facts(Arc::from(Vec::new()), |_| FixedFacts::default());
    engine.sweep(Instant::now());
    engine.sweep(Instant::now());
    let early = tokio::time::timeout(Duration::from_millis(100), turn.as_mut()).await;
    assert!(early.is_err(), "the ticket waits for its pair's load limit");

    feed.publish(&reports(0));
    settle().await;
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(held(engine).0[0], 0.0, "a turn puts nothing on a worker");
    let left: Said<'_> = (&[], &[1; 1]);
    let shed = engine
        .place(&request(&three, left, Some(item), Some(ticket)))
        .map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item: {shed:?}"
    );
    // The turn reserves the prefill's room until the decision sheds the request.
    let next = engine.place(&request(&three, left, None, None));
    let next = next.expect("the turn ended with the answer");
    let (used, booked) = held(engine);
    assert_eq!((used[0], booked), (1.0, 1), "the next request's part");
    drop(next);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn an_overloaded_encoder_holds_no_request() {
    let engine = gated_by_encoders();
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    publish_reports(engine, &queued(&[3]));
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode, ticket| engine.place(&request(&three, said, encode, ticket));

    let first = place(Some(item), None).expect("three wait where four fit");
    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &queued(&[5]));
    let placed = place(Some(item), None).expect("no report wait");
    let bare = place(None, None).expect("no item");
    assert_eq!(placed.encoders.workers().len(), 1);
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(held(engine).0[1], 5.0);
    drop((first, placed, bare));
}

/// An item falls outside the pair plan. Even at capacity the binding declines the request
/// for the host to place, with no scheduler count, booking or ticket.
#[test]
fn no_hold_takes_a_request_with_an_item_of_another_plans_binding() {
    let lines = json!({ "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("the presets");
    let engine = holding(pair, lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let first = place(None).expect("room: the pair's own road");
    assert_eq!(held(engine), (vec![1.0], 1));
    let declined = place(Some(item)).map(drop);
    let under_its_binding = matches!(
        declined,
        Err(Unplaced::Shed {
            emptied_by: BINDING,
            ..
        })
    );
    assert!(under_its_binding, "declined at once: {declined:?}");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "the pair's");
    assert_eq!(held(engine), (vec![1.0], 1), "nothing more is booked");
    let bare = place(None).map(drop);
    assert!(
        matches!(bare, Err(Unplaced::Held(_))),
        "one with no item waits as a pair: {bare:?}"
    );
    drop(first);
}
